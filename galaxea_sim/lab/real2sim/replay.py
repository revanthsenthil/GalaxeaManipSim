"""Send recorded commands of the real YAM pair to its simulated copy, and see whether the same thing happens.

python -m galaxea_sim.lab.real2sim.replay <folder> --what demos|rollouts [--only 0,1] [--film]
folder holds yam.npz, yam_calib.json, drives.json, plate.npy (and rollouts.npz)."""
import argparse
import json
from pathlib import Path

import imageio
import numpy as np

from .bench import BLOCK, YamBench, yaw_of


class Score:
    """How far a try got: reached, picked, carried over the green block, stacked."""
    def __init__(self, bench):
        self.b, self.high, self.over, self.near = bench, 0.0, 9.9, 9.9

    def update(self):
        o, g = self.b.block("orange").p, self.b.block("green").p
        hand = self.b.env.robot.left_ee_link.entity_pose
        grip = hand.p + hand.to_transformation_matrix()[:3, :3] @ self.b.calib["offset"]
        self.near = min(self.near, float(np.linalg.norm(grip - o)))
        self.high = max(self.high, float(o[2] - self.b.top - BLOCK / 2))
        if o[2] > self.b.top + BLOCK:
            self.over = min(self.over, float(np.linalg.norm(o[:2] - g[:2])))

    def result(self):
        picked = self.high > 0.03
        stage = "stacked" if self.b.stacked else "over the green block" if picked and self.over < 0.03 else "picked" if picked else "reached" if self.near < 0.03 else "nothing"
        return dict(stacked=self.b.stacked, picked=picked, stage=stage, nearest_cm=round(100 * self.near, 1), lift_cm=round(100 * self.high, 1), over_cm=round(100 * self.over, 1))


def play(bench, states, actions, orange, green, yaw, film=None, every=2, mode="physics", real=None):
    """mode physics: only the commands are used. mode exact: the arm is put where it really was (no physics)."""
    bench.reset(states[0], orange, green, yaw)
    for _ in range(15):  # let the blocks settle under the resting arm
        bench.step(states[0])
    bench.pose_robot(states[0])
    score, err = Score(bench), []
    for t in range(len(actions)):
        if mode == "exact":
            bench.pose_robot(states[t])
        else:
            bench.step(actions[t])
            if t + 1 < len(states):
                err.append(bench.state[:6] - states[t + 1][:6])
        score.update()
        if film is not None and t % every == 0:
            film(bench, t)
    for _ in range(30 if mode == "physics" else 0):
        bench.step(actions[-1])
    out = score.result()
    if err:
        out["joint_rmse"] = round(float(np.sqrt(np.mean(np.square(err)))), 4)
    return out


def load(folder, what):
    f = Path(folder)
    calib = json.loads((f / "yam_calib.json").read_text())
    if what == "demos":
        d = dict(np.load(f / "yam.npz"))
        return calib, [dict(name=f"demo_{e:02d}", states=d["state"][d["ep"] == e], actions=d["action"][d["ep"] == e], orange=calib["blocks"][e][0],
                            green=calib["blocks"][e][1], yaw=calib["yaw"][e], real="stacked", start=int(np.argmax(d["ep"] == e))) for e in range(10)]
    d = np.load(f / "rollouts.npz", allow_pickle=True)
    return calib, [d[k].item() for k in d.files]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--what", default="demos")
    p.add_argument("--only")
    p.add_argument("--film", action="store_true")
    p.add_argument("--quality", default="fast")
    p.add_argument("--jitter", type=int, default=0, help="also try this many starts with the block moved by up to 5 mm")
    a = p.parse_args()
    calib, runs = load(a.folder, a.what)
    out = Path(a.folder) / f"replay_{a.what}"
    out.mkdir(exist_ok=True)
    plate = np.load(Path(a.folder) / "plate.npy")
    b = YamBench(calib, quality=a.quality, plate=plate, drives=str(Path(a.folder) / "drives.json"))
    for i in map(int, a.only.split(",")) if a.only else range(len(runs)):
        r = runs[i]
        orange, green = (r["orange"], r["green"]) if "orange" in r else (b.on_table(*r["orange_px"]), b.on_table(*r["green_px"]))
        writer = imageio.get_writer(out / f"{r['name']}.mp4", fps=15, codec="libx264", quality=8, macro_block_size=8) if a.film else None

        def film(bench, t):
            v = bench.look(real_background=True)
            writer.append_data(np.concatenate([v["top"], v["left"]], 1))
        rng = np.random.default_rng(i)
        for k in range(1 + a.jitter):
            move = rng.uniform(-0.005, 0.005, (2, 2)) if k else np.zeros((2, 2))
            res = play(b, r["states"], r["actions"], np.add(orange, move[0]), np.add(green, move[1]), r.get("yaw", 0.0), film if a.film and not k else None)
            print(json.dumps(dict(name=r["name"], start=k, real=r["real"], **res)), flush=True)
        if writer:
            writer.close()
