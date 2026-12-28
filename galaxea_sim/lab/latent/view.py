"""The web page: a robot's video next to the path its hidden vector takes. Reads every latent_<model>.npy it finds.

  python view.py runs/latent --out runs/latent/page [--show runs/latent/mine] [--episodes 5]
  cd runs/latent/page && python -m http.server 8080 --bind 127.0.0.1

Maps and readers are fitted on the training episodes of the folder. The page shows its test episodes, and all of --show.
"""
import argparse
import base64
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from memory import QUESTIONS, load, probe, split_of

KEEP = 24  # main directions kept for the page
LABELS = {"resnet18": "Camera picture only (ResNet-18)", "g05": "G0.5, last layer", "g05_mid": "G0.5, middle layer", "resnet18+now": "Trained, without memory",
          "resnet18+gru": "GRU memory", "resnet18+attention": "Attention memory", "resnet18+fastweights": "Fast-weight memory"}


def packed(a):
    """Whole numbers -127..127 in base64, and the size of one unit."""
    unit = max(float(np.abs(a).max()), 1e-9) / 127
    return dict(unit=unit, shape=list(a.shape), b=base64.b64encode(np.round(a / unit).astype(np.int8).tobytes()).decode())


def main_directions(x):
    mean = x.mean(0)
    _, s, v = np.linalg.svd(x - mean, full_matrices=False)
    return mean, v[:KEEP], (s ** 2 / (s ** 2).sum())[:KEEP]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--show", type=Path, nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=5, help="test episodes per robot on the page")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = sorted({f.stem[7:] for f in args.folder.rglob("latent_*.npy")}, key=lambda m: (list(LABELS).index(m) if m in LABELS else 99, m))
    shown, meta = {}, dict(models=[], questions={}, episodes=[])
    (args.out / "episodes").mkdir(parents=True, exist_ok=True)
    (args.out / "videos").mkdir(exist_ok=True)
    for m in models:
        eps, names = load(args.folder, m)
        meta["questions"] = names if len(names) >= len(meta["questions"]) else meta["questions"]
        train = [e for e in eps if split_of(e["seed"]) == "train"]
        test = [e for e in eps if split_of(e["seed"]) == "test"]
        mean, axes, share = main_directions(np.concatenate([e["x"] for e in train])[::3])
        always = lambda e: np.ones(len(e["rows"]), bool)  # noqa: E731
        scores, readers = probe(train, test, "x", device, when=always)
        spread = np.concatenate([e["x"] for e in train])[::3]
        views = {}
        for q, (mu, sd, w, _) in readers.items():  # the two directions that best tell this question's answers apart
            w = w - w.mean(1, keepdims=True)
            z = ((spread - mu) / sd) @ w
            turn = np.linalg.svd(z - z.mean(0), full_matrices=False)[2][:2]
            views[q] = (mu, sd, w @ turn.T)
        meta["models"].append(dict(id=m, name=LABELS.get(m, m), size=int(spread.shape[1]), share=[round(float(s), 4) for s in share], robots=sorted({e["robot"] for e in eps}),
                                   scores=probe(train, test, "x", device)[0], trained_on=len(train), tested_on=len(test)))
        extra = [e | dict(extra=True) for f in args.show for e in load(f, m)[0]]
        per = {}
        for e in [*test, *extra]:
            per[e["robot"]] = per.get(e["robot"], 0) + (not e.get("extra"))
            if per[e["robot"]] > args.episodes and not e.get("extra"):
                continue
            key = f"{e['robot']}_{'run_' if e.get('extra') else ''}{e['seed']:04d}"
            ep = shown.setdefault(key, dict(id=key, robot=e["robot"], task=e["task"], success=e["success"], own=bool(e.get("extra")), folder=e["folder"], rows=e["rows"], models={}))
            x = e["x"]
            ep["models"][m] = dict(main=packed((x - mean) @ axes.T), by={q: packed(((x - mu) / sd) @ d) for q, (mu, sd, d) in views.items()},
                                   says={q: [int(v) for v in (((x - mu) / sd) @ w + b).argmax(1)] for q, (mu, sd, w, b) in readers.items()})
        print(m, {q: s["right"] for q, s in meta["models"][-1]["scores"].items()}, flush=True)
    for key, ep in shown.items():
        shutil.copy(ep.pop("folder") / "video.mp4", args.out / "videos" / f"{key}.mp4")
        rows = ep.pop("rows")
        ep["skill"], ep["prompt"] = [r["skill"] for r in rows], [r["prompt"] for r in rows]
        ep["true"] = {q: [r.get(q, "0") for r in rows] for q in QUESTIONS}
        (args.out / "episodes" / f"{key}.json").write_text(json.dumps(ep))
        meta["episodes"].append(dict(id=key, robot=ep["robot"], task=ep["task"], success=ep["success"], own=ep["own"], taps=[ep["true"][q][-1] for q in QUESTIONS[:2]],
                                     moved=ep["true"][QUESTIONS[2]][-1], start=ep["true"][QUESTIONS[3]][-1], samples=len(rows)))
    probes = {f.stem: json.loads(f.read_text()) for f in sorted(args.folder.glob("probes_*.json"))}
    meta["left_out"] = {v["without"]: {k: s for k, s in v["probes"].items()} for v in probes.values() if v["without"]}
    (args.out / "meta.json").write_text(json.dumps(meta))
    shutil.copy(Path(__file__).parent / "page.html", args.out / "index.html")
    print("page:", args.out / "index.html", len(shown), "episodes")


if __name__ == "__main__":
    main()
