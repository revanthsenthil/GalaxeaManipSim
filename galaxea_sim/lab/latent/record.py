"""Turn a finished episode of skills into what a model may see (pictures, robot state) and what it should know (facts), every
few control steps. The facts come from the skill log and the recorded poses, never from a model.

  python -m galaxea_sim.lab.latent.record --runs runs/<run of rollout --task>  --out runs/latent/mine
  python -m galaxea_sim.lab.latent.record --robot yam --seeds 0 20 --out runs/latent/yam     (random memory tasks, made here)
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from .. import demos
from ..env import LabEnv
from ..library import PlanEpisode
from ..scene import load_scene
from .tasks import HOMES, remember

EVERY = 5      # control steps between samples: 3 a second
MOST_TAPS = 5  # counts above this are one group
G05 = dict(yam="bimanual_yam", r1lite="galaxea_r1lite", ur5="robomindv2_UR5")  # robots whose state is also saved the way G0.5 wants it


def side_of(y):
    return min(HOMES, key=lambda k: abs(HOMES[k] - y))


def facts_at(log, steps, first_y):
    """What is known at each of these control steps. first_y: object name -> where it stood at the start (left is positive)."""
    skills = [e for e in log if "skill" in e and e["step"] > e["first"]]
    thing = lambda e: next((n for n in sorted(first_y, key=len, reverse=True) if n in e["prompt"]), None)  # noqa: E731
    tapped = sorted({thing(e) for e in skills if e["skill"] == "tap"} - {None})
    rows = []
    for t in steps:
        now = next((e for e in skills if e["first"] <= t < e["step"]), skills[-1])
        done = [e for e in skills if e["met"] and e["step"] <= t]
        taken = [thing(e) for e in done if e["skill"] == "grasp"]
        row = {"skill": now["skill"], "within": "/".join([*now["of"], now["skill"]]), "prompt": now["prompt"], "attempt": now["attempt"]}
        row |= {f"taps on the {o}": str(min(MOST_TAPS, sum(e["skill"] == "tap" and thing(e) == o for e in done))) for o in tapped}
        row["object in play"] = taken[-1] if taken else "none yet"
        row["where it started"] = side_of(first_y[taken[-1]]) if taken else "none yet"
        rows.append(row)
    return rows


def record(env, h5, out):
    """Replays a saved episode exactly. Writes views.npz, facts.json and video.mp4."""
    import imageio.v2 as imageio
    out.mkdir(parents=True, exist_ok=True)
    demo = demos.load_demo(h5)
    with h5py.File(h5, "r") as f:
        meta = json.loads(f.attrs["meta_json"])
    steps = list(range(0, len(demo), EVERY))
    data, frames, policy = {}, [], None
    if env.lab_robot in G05:
        sys.path.insert(0, str(Path(__file__).parents[3] / "xmem"))
        from policy_client import G05Policy
        policy = G05Policy("", G05[env.lab_robot])
    for t, _ in demos.play(env, demo):
        if t % EVERY:
            continue
        row = {f"image_{c.name}": np.asarray(Image.fromarray(env.picture(c.name)).resize((224, 224), Image.BILINEAR)) for c in env.cameras}
        row["state"] = np.concatenate([env.robot.get_qpos()[getattr(env, f"{s}_arm_joint_indices")] for s in env.arm_sides]).astype(np.float32)
        if policy:
            row |= {f"g05_{k}": v for k, v in policy.observation(env, "")["state"].items()}
        for k, v in row.items():
            data.setdefault(k, []).append(v)
        frames.append(np.asarray(Image.fromarray(env.picture("scene")).resize((640, 360), Image.BILINEAR)))
    np.savez_compressed(out / "views.npz", steps=steps, **{k: np.array(v) for k, v in data.items()})
    with imageio.get_writer(out / "video.mp4", fps=15 / EVERY * 5, codec="libx264", pixelformat="yuv420p", macro_block_size=2,
                            ffmpeg_params=["-crf", "27", "-g", "5", "-threads", "1", "-movflags", "+faststart"]) as v:
        for f in frames:
            v.append_data(f)
    first_y = {it["name"]: float(demo.objects[it["key"]][0][1]) for it in env.objects}
    (out / "facts.json").write_text(json.dumps(dict(robot=env.lab_robot, task=meta["instruction"], success=meta["result"]["success"], every=EVERY,
                                                    rows=facts_at(meta["log"], steps, first_y))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", type=Path, help="folders with saved episodes of skills")
    p.add_argument("--robot")
    p.add_argument("--seeds", type=int, nargs=2, help="first, and one past the last")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if bool(args.runs) == bool(args.robot and args.seeds):
        p.error("give either --runs, or --robot and --seeds")
    env, made_for = None, None
    jobs = sorted(h for r in args.runs for h in r.rglob("episode.h5")) if args.runs else list(range(*args.seeds))
    for i, job in enumerate(jobs):
        out, t0 = args.out / f"{i if args.runs else job:04d}", time.time()
        if (out / "facts.json").exists():
            continue
        try:
            if args.runs:
                spec = json.loads((job.parents[1] / "config.json").read_text())["scene"]
                if made_for != spec:
                    env, made_for = LabEnv(spec, quality="fast"), spec
                record(env, job, out)
                said = "recorded"
            else:
                task = remember(job, args.robot)
                env = env or LabEnv(task["scene"], quality="fast", robot=args.robot)
                env.scene_spec["objects"] = load_scene(task["scene"])["objects"]  # the same things at this seed's places
                env.reset(seed=job)
                ep = PlanEpisode(env, job, task["steps"], task["say"], attempts=4)
                for _ in ep.run():
                    pass
                record(env, ep.save(out / "episode.h5", seed=job), out)
                said = "ok" if ep.result["success"] else ep.result["reason"]
        except Exception as e:  # keep going, and show it
            said = f"error {type(e).__name__}: {e}"
            traceback.print_exc()
        print(f"{args.robot or job} {job if args.robot else ''}: {said} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
