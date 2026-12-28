"""Record scripted demos of a lab scene with camera images, for training G0.5. Step 1 of 2: xmem/demos_to_lerobot.py is next.

Usage: python xmem/record_demos.py --scene cube_bowl --robot yam --seeds 1001-1005 --out datasets/yam_demos
Writes one <scene>_<seed>.npz per successful demo. Row t holds what the robot sees and the command it is given then, 15 a second:
  head, left_wrist, right_wrist  images, 640x360       task   the instruction of that step
  state, action                  left arm, left gripper, right arm, right gripper. Radians, grippers 0 closed .. 1 open
The scripted robot plans for a moment before it moves. All but LEAD steps of that wait are cut, or G0.5 learns to stand still.
Demos that fail, or that needed a second try, are left out. Seeds already recorded are skipped.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from galaxea_sim.lab.env import CONTROL_HZ, LabEnv  # noqa: E402
from galaxea_sim.lab.episode import Episode  # noqa: E402
from galaxea_sim.lab.skills import make_policy  # noqa: E402
from policy_client import rgb  # noqa: E402

LEAD, TAIL = 2, 5      # steps kept before the first movement and after the last one
MOVES = 0.002, 0.02    # smallest change of command that counts as moving: joints (rad), grippers (share of opening)
CAMERAS = ("head", "left_wrist", "right_wrist")


def row(env, obs, kind):
    """left arm, left gripper, right arm, right gripper from an observation. kind: position (measured) or position_cmd."""
    part = obs["upper_body_observations" if kind == "position" else "upper_body_action_dict"]
    out = []
    for side, opening in zip(("left", "right"), env.max_open):
        out += [np.ravel(part[f"{side}_arm_joint_{kind}"]), np.ravel(part[f"{side}_arm_gripper_{kind}"])[:1] / opening]
    return np.concatenate(out).astype(np.float32)


def look(env):
    return [np.asarray(Image.fromarray(rgb(c)).resize((640, 360), Image.BILINEAR)) for c in env.cameras]


def trim(action, arm_dof):
    """The slice of rows to keep: from just before the first movement to just after the last."""
    limit = np.full(action.shape[1], MOVES[0])
    limit[[arm_dof, 2 * arm_dof + 1]] = MOVES[1]
    moving = np.flatnonzero((np.abs(np.diff(action, axis=0)) > limit).any(1))
    return slice(max(moving[0] + 1 - LEAD, 0), min(moving[-1] + 2 + TAIL, len(action)))


def record(env, seed, max_steps):
    env.reset(seed=seed)
    ep = Episode(env, make_policy("scripted", seed=seed), env.scene_spec["instruction"], max_steps=max_steps)
    images = [look(env)]
    for _ in ep.run():
        images.append(look(env))
    if not ep.result["success"] or any(e.get("attempt", 1) > 1 for e in ep.log):
        return None, ep.result["reason"]
    seen = [ep.start, *ep.steps]
    assert len(images) == len(seen)
    state = np.stack([row(env, o, "position") for o in seen[:-1]])
    action = np.stack([row(env, o, "position_cmd") for o in seen[1:]])  # the command that leads to the next row
    keep = trim(action, len(env.left_arm_joint_indices))
    task = [str(o["language_instruction"]) for o in seen[1:]]
    last = next(t for t in reversed(task) if t != ep.instruction) if set(task) != {ep.instruction} else ep.instruction
    task = [last if t == ep.instruction else t for t in task]  # the closing hold belongs to the last step
    return dict({c: np.stack([im[i] for im in images[:-1]])[keep] for i, c in enumerate(CAMERAS)},
                state=state[keep], action=action[keep], task=np.array(task)[keep], seed=seed, fps=CONTROL_HZ), "ok"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", default="cube_bowl")
    p.add_argument("--robot", default="yam")
    p.add_argument("--seeds", required=True, help="first-last")
    p.add_argument("--out", type=Path, default=Path("datasets/yam_demos"))
    p.add_argument("--max-steps", type=int, default=900)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    first, last = map(int, args.seeds.split("-"))
    env = LabEnv(args.scene, quality="fast", robot=args.robot)
    for seed in range(first, last + 1):
        path, t0 = args.out / f"{Path(args.scene).stem}_{seed}.npz", time.time()
        if path.exists():
            continue
        demo, why = record(env, seed, args.max_steps)
        if demo:
            part = path.with_suffix(".part.npz")
            np.savez(part, **demo)
            part.rename(path)
        print(f"{path.name}: {'%d steps' % len(demo['state']) if demo else 'left out, ' + why}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
