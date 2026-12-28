"""Drills: one short plan per skill, all in one scene, to measure every skill on every robot.

  python -m galaxea_sim.lab.drills --robot yam --episodes 5 --seed 11 --out runs/drills
  python -m galaxea_sim.lab skills --measure runs/drills/*
"""
import argparse
from pathlib import Path

from .env import LabEnv
from .library import PlanEpisode, PlanError
from .rollout import run_batch

CUBES = [dict(id="red_cube", x=0.44, y=0.22), dict(id="blue_cube", x=0.44, y=-0.22)]
SCENES = {  # the middle of the table is where nothing is in the way of any robot's resting hands
    "mat": [dict(id="red_mat", x=0.58, y=0.0, fixed=True), *CUBES, dict(id="green_cube", x=0.43, y=0.05)],
    "basket": [dict(id="yellow_basket", x=0.54, y=0.0, fixed=True), *CUBES]}
WITH_BASKET = ("pour_over", "drop_in", "gather")
DRILLS = {
    "point_at": [{"point_at": "red cube"}, {"point_at": "blue cube"}],
    "circle": [{"circle": "red cube"}, {"circle": "blue cube"}],
    "press": [{"press": ["red cube", 1.0]}, {"press": ["blue cube", 1.0]}],
    "tap": [{"tap": "red cube"}, {"tap": "blue cube"}],
    "wave": [{"wave": 2}, "home"],
    "push": [{"push": ["green cube", [0.43, -0.05]]}, "home"],
    "nudge": [{"nudge": ["green cube", [0.05, 0.0]]}, "home"],
    "shake_it": [{"shake_it": ["red cube", 3]}],
    "show_it": [{"show_it": "blue cube"}],
    "pour_over": [{"pour_over": ["red cube", "yellow basket"]}],
    "wipe_with": [{"wipe_with": ["red cube", "red mat"]}],
    "drag_to": [{"drag_to": ["green cube", [0.43, -0.04]]}, "home"],
    "drop_in": [{"drop_in": ["red cube", "yellow basket"]}, "home"],
    "reorient": [{"reorient": ["green cube", 40]}, "home"],
    "put_aside": [{"put_aside": "green cube"}, "home"],
    "gather": [{"gather": [["red cube", "blue cube"], "yellow basket"]}, "home"],
    "stack_unstack": [{"stack": ["red mat", "green cube", "blue cube"]}, {"unstack": ["green cube", "blue cube"]}, "home"],
    "cycle": [{"cycle": ["red cube", "green cube", "blue cube"]}, "home"],
    "line_up": [{"line_up": ["red cube", "green cube", "blue cube"]}, "home"],
    "look_around": [{"look_around": 20}],
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot", required=True)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--only", nargs="*", default=list(DRILLS))
    p.add_argument("--out", type=Path, default=Path("runs/drills"))
    args = p.parse_args()
    env = None
    for name in args.only:
        out = args.out / f"{args.robot}_{name}"
        if (out / "summary.json").exists():
            continue
        kind = "basket" if name in WITH_BASKET else "mat"
        spec = dict(name="drills", table="oak", randomize=dict(xy=0.015, yaw=15), robot=args.robot, objects=SCENES[kind])
        if env is None:
            env = LabEnv(spec, quality="fast", robot=args.robot)
        env.scene_spec["objects"] = [dict(o) for o in SCENES[kind]]
        try:
            env.reset(seed=args.seed)
            PlanEpisode(env, args.seed, DRILLS[name])
        except PlanError as e:
            print(f"{args.robot} {name}: not for this robot ({e})", flush=True)
            continue
        said = []
        _, s = run_batch(env, None, name, args.episodes, args.seed, "none", out, make_episode=lambda seed: PlanEpisode(env, seed, DRILLS[name]), say=said.append)  # noqa: B023
        print(f"{args.robot} {name}: {s['successes']} of {s['scored']}", *[f"\n    {m}" for m in said if "FAILED" in m], flush=True)


if __name__ == "__main__":
    main()
