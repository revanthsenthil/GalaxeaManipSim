"""A short film and the 3D path of the hands for every measured skill, for a web page.

  python -m galaxea_sim.lab.gallery runs/drills --robot yam --out runs/gallery

Takes the first drill that worked (or, if none did, the first one). Writes <robot>_<skill>.mp4 and <robot>_<skill>.json, with
positions in centimeters from the middle of the table top."""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import transforms3d as t3d
from PIL import Image

from . import demos
from .env import LabEnv
from .library import Hands, sk


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path)
    p.add_argument("--robot", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env, tool = None, Hands(0)
    for run in sorted(args.runs.glob(f"{args.robot}_*/summary.json")):
        name, rows = run.parent.name, json.loads(run.read_text())["rows"]
        if (args.out / f"{name}.json").exists():
            continue
        best = next((r for r in rows if r["success"]), rows[0])
        demo = demos.load_demo(run.parent / f"ep_{best['episode']:03d}" / "episode.h5")
        if env is None:
            env = LabEnv(dict(name="gallery", robot=args.robot, table="oak"), quality="fast")
        c, hands, things, frames = env.tabletop_center_in_world, [], [], []
        c = np.array([c[0], c[1], env.table_top_z])
        for t, _ in demos.play(env, demo):
            if t % 2 == 0:
                tips = []
                for s in env.arm_sides:
                    hand = getattr(env.robot, f"{s}_ee_link").entity_pose
                    tips.append(np.round(100 * (hand.p + t3d.quaternions.quat2mat(hand.q) @ tool._local_approach(env, s) * sk.PAD - c), 1).tolist())
                hands.append(tips)
                things.append([np.round(100 * (np.asarray(env._box_frame(o).p) - c), 1).tolist() for o in env.items])
            if t % 3 == 0:
                frames.append(np.asarray(Image.fromarray(env.picture("scene")).resize((480, 270), Image.BILINEAR)))
        with imageio.get_writer(args.out / f"{name}.mp4", fps=15, codec="libx264", pixelformat="yuv420p", macro_block_size=2,
                                ffmpeg_params=["-crf", "29", "-g", "15", "-threads", "1", "-movflags", "+faststart"]) as v:
            for f in frames:
                v.append_data(f)
        (args.out / f"{name}.json").write_text(json.dumps(dict(robot=args.robot, skill=name[len(args.robot) + 1:], worked=best["success"], reason=best["reason"], sides=list(env.arm_sides), hands=hands,
                                                               things=things, names=[o["name"] for o in env.items], sizes=[np.round(100 * o["size"], 1).tolist() for o in env.items]), separators=(",", ":")))
        print(name, len(hands), "samples", flush=True)


if __name__ == "__main__":
    main()
