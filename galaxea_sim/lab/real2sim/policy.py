"""Let the policy that was fine-tuned on the real YAM demos drive the simulated copy, the way it ran on the real robot: 30 steps
per plan at 30 Hz, each joint at most 0.5 rad/s, waiting while it plans.

python -m galaxea_sim.lab.real2sim.policy <folder> --view photo|sim --starts demos|rollouts|new --only 0,1 --name sp16
The policy runs in its own server (MolmoAct2's serve_policy.py, /act). Nothing here is trained on simulated pictures."""
import argparse
import json
import time
import urllib.request
from pathlib import Path

import imageio
import numpy as np

from .bench import YamBench
from .replay import Score, load

PROMPT = "pick up the orange block and place it on top of the green block"
SPEED = 0.5 / 30  # rad per step, as on the real robot


def ask(url, views, state):
    import base64
    import io
    from PIL import Image

    def png(im):
        b = io.BytesIO()
        Image.fromarray(im).save(b, "PNG")
        return base64.b64encode(b.getvalue()).decode()
    body = json.dumps(dict(images=[png(views[k]) for k in ("top", "left", "right")], state=[float(x) for x in state], instruction=PROMPT)).encode()
    with urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"}), timeout=120) as r:
        out = json.loads(r.read())
    if "actions" not in out:
        raise RuntimeError(out)
    return np.array(out["actions"], float)


def drive(bench, url, start, orange, green, yaw, view, plans=25, wait=34, film=None, match=None):
    bench.reset(start, orange, green, yaw)
    for _ in range(15):
        bench.step(start)
    score, command, seen, still, last = Score(bench), np.array(start, float), [], 0, None
    for n in range(plans):
        v = bench.look(real_background=view != "sim")
        v = match(v) if match else v
        if n == 0:
            seen = v
        chunk = ask(url, v, bench.state)
        for _ in range(wait):  # the arm holds still for the 1.1 s the real policy took to plan
            bench.step(command)
        for a in chunk[:30]:
            arm = [*range(6), *range(7, 13)]
            command[arm] += np.clip(a[arm] - command[arm], -SPEED, SPEED)
            command[[6, 13]] = a[[6, 13]]
            bench.step(command)
            score.update()
            if film:
                film(bench)
        if bench.stacked and bench.state[1] < 0.3:
            break
        now = bench.block("orange").p  # dropped, and not touched again for 8 plans: it is over
        still = still + 1 if score.high > 0.03 and last is not None and np.linalg.norm(now - last) < 0.003 and now[2] < bench.top + 0.03 else 0
        last = now
        if still >= 8:
            break
    for _ in range(30):
        bench.step(command)
    return dict(plans=n + 1, **score.result()), seen


def color_match(folder):
    """Shift each simulated camera's colors to the average and spread of real first frames (demos 0-6 only)."""
    z = np.load(Path(folder) / "colors.npz")

    def match(v):
        out = dict(v)
        for k in ("left", "right"):
            a, b = z[f"{k}_gain"], z[f"{k}_shift"]
            out[k] = np.clip(v[k] * a + b, 0, 255).astype(np.uint8)
        return out
    return match


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--url", default="http://127.0.0.1:8211/act")
    p.add_argument("--view", choices=("sim", "photo", "photo+color"), default="photo")
    p.add_argument("--starts", choices=("demos", "rollouts", "new"), default="demos")
    p.add_argument("--only")
    p.add_argument("--name", default="policy")
    p.add_argument("--plans", type=int, default=25)
    p.add_argument("--quality", default="fast")
    a = p.parse_args()
    calib, runs = load(a.folder, "rollouts" if a.starts == "rollouts" else "demos")
    out = Path(a.folder) / f"policy_{a.name}_{a.starts}_{a.view}"
    out.mkdir(exist_ok=True)
    b = YamBench(calib, quality=a.quality, plate=np.load(Path(a.folder) / "plate.npy"), drives=str(Path(a.folder) / "drives.json"))
    match = color_match(a.folder) if a.view == "photo+color" else None
    for i in map(int, a.only.split(",")) if a.only else range(len(runs)):
        r, t0 = runs[i % len(runs)], time.time()
        if (out / f"{f'new_{i:02d}' if a.starts == 'new' else r['name']}.json").exists():
            continue
        orange, green = (r["orange"], r["green"]) if "orange" in r else (b.on_table(*r["orange_px"]), b.on_table(*r["green_px"]))
        if a.starts == "new":  # not in the training data: the orange block anywhere in the area the demos covered, plus 2 cm
            rng = np.random.default_rng(1000 + i)
            lo, hi = np.min([q[0] for q in calib["blocks"]], 0) - 0.02, np.max([q[0] for q in calib["blocks"]], 0) + 0.02
            orange, r = rng.uniform(lo, hi), {**r, "name": f"new_{i:02d}", "yaw": rng.uniform(-0.4, 0.4), "real": None}
        w = imageio.get_writer(out / f"{r['name']}.mp4", fps=15, codec="libx264", quality=8, macro_block_size=8)
        count = [0]

        def film(bench):
            count[0] += 1
            if count[0] % 4 == 0:
                v = bench.look(real_background=True)
                w.append_data(np.concatenate([v["top"], v["left"]], 1))
        res, seen = drive(b, a.url, r["states"][0], orange, green, r.get("yaw", 0.0), a.view, a.plans, film=film, match=match)
        w.close()
        imageio.imwrite(out / f"{r['name']}_sees.jpg", np.concatenate([seen[k] for k in ("top", "left", "right")], 1))
        row = dict(name=r["name"], policy=a.name, view=a.view, real=r["real"], real_policy=r.get("policy"), seconds=round(time.time() - t0, 1), **res)
        (out / f"{r['name']}.json").write_text(json.dumps(row))
        print(json.dumps(row), flush=True)
