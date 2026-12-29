"""The web page: which latent representation to go for. Reads variants.jsonl and the vectors variants.py --save left.
Run methods.py with the same --out for the figures 1 to 9 of the page (methods.json).

  python compare.py runs/latent-fresh --main objects+touch --inputs runs/latent-fresh/inputs.jsonl --out runs/latent-page
  cd runs/latent-page && python -m http.server 8080 --bind 127.0.0.1

Every map and reader is fitted on training episodes; the page shows test episodes of tasks that every robot did.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import variants as V
from memory import QUESTIONS, split_of
from view import packed

EYES = {"resnet18@shared": "ResNet-18", "dinosiglip@shared": "DINOv2 + SigLIP", "openvla@shared": "OpenVLA", "smolvla@shared": "SmolVLA", "pi05@shared": "π0.5",
        "qwen3vl@shared": "Qwen3-VL", "owl@shared": "OWLv2 (finds objects)", "g05_mid": "G0.5"}
APART = ("r1pro",)
SCORES = ("taps", "taps_red", "taps_blue", "in_play", "start", "skill", "robot", "across")


def spread(values, robots, draws=2000):
    """95% interval of a mean over robots: robots drawn again and again."""
    each = [np.mean([v for v, r in zip(values, robots) if r == k]) for k in sorted(set(robots))]
    rng = np.random.default_rng(0)
    means = np.mean(rng.choice(each, (draws, len(each))), 1)
    return [round(float(np.quantile(means, q)), 3) for q in (0.025, 0.975)]


def results(path):
    """One entry per input and kind: scores on robots seen in training, on robots left out, and after a few of their episodes.
    R1 Pro is kept out of the means over left-out robots: its cubes stand at other places, so the answer means something else there."""
    rows, out = [json.loads(line) for line in path.read_text().splitlines()], {}
    for r in rows:
        for part in ("scores", "few_scores", "usual", "long", "long_usual"):
            if part in r:
                r[part]["taps"] = (r[part]["taps_red"] + r[part]["taps_blue"]) / 2
        out.setdefault((r["eyes"], r["kind"]), []).append(r)
    table = []
    for (eyes, kind), rs in out.items():
        row = dict(eyes=eyes, kind=kind, about=V.KINDS.get(kind, "The input itself, no training"))
        seen, left = [r for r in rs if not r["without"]], [r for r in rs if r["without"] and r["without"] not in APART]
        for name, part, key in (("seen", seen, "scores"), ("new", left, "scores"), ("few", left, "few_scores")):
            if part:
                row[name] = {q: round(float(np.mean([r[key][q] for r in part])), 3) for q in SCORES if q in part[0][key]}
                row[name]["runs"], row[name]["usual"] = len(part), {q: round(float(np.mean([r["usual"][q] for r in part])), 3) for q in part[0]["usual"]}
        if left:
            row["new"]["range"] = {q: spread([r["scores"][q] for r in left], [r["without"] for r in left]) for q in ("start", "taps", "taps_blue", "skill")}
        if seen:
            far = [r for r in seen if "long" in r]
            if far:
                row["long"] = {q: round(float(np.mean([r["long"][q] for r in far])), 3) for q in ("start", "taps", "skill")}
                row["long"]["usual"] = {q: round(float(np.mean([r["long_usual"][q] for r in far])), 3) for q in ("start", "taps", "skill")}
        row["each"] = {k: {q: round(float(np.mean([r["scores"][q] for r in rs if r["without"] == k])), 3) for q in ("start", "taps", "skill")} for k in sorted({r["without"] for r in rs if r["without"]})}
        if any(r.get("clue") for r in rs):                    # made on recordings in which small shifts tell the answers: see tasks.py
            row["clue"] = True
        table.append(row)
    return table


def views(eps, names, keep, device):
    """Main directions, and for every question the three directions that best tell its answers apart."""
    train = [e for e in eps if split_of(e["seed"]) == "train" and e["seed"] < V.LONG]
    a = np.concatenate([e["h"][::2] for e in train])
    y, held = np.concatenate([e["y"][::2] for e in train]), np.concatenate([e["held"][::2] for e in train])
    mean = a.mean(0)
    var, axes = np.linalg.eigh(np.cov((a - mean).T))
    axes, s = axes.T[::-1], np.sqrt(np.maximum(var[::-1], 0))
    main = lambda x: (x - mean) @ axes[:keep].T  # noqa: E731
    out = {}
    for i, q in enumerate((*QUESTIONS, "skill")):
        rows = held if q != "skill" else np.ones(len(a), bool)
        x, t = a[rows][:, :] - mean, y[rows, i]
        low = x @ axes[:min(48, len(axes))].T
        mid = np.stack([low[t == k].mean(0) for k in np.unique(t)])
        within = sum(((low[t == k] - m).T @ (low[t == k] - m)) for k, m in zip(np.unique(t), mid)) / len(low)
        w, u = np.linalg.eigh(within + 0.05 * np.trace(within) / len(within) * np.eye(len(within)))
        white = u / np.sqrt(w)
        turn = np.linalg.svd((mid - mid.mean(0)) @ white, full_matrices=False)[2][:3]
        out[q] = (white @ turn.T, low.mean(0))
    by = lambda q, x: ((x - mean) @ axes[:min(48, len(axes))].T - out[q][1]) @ out[q][0]  # noqa: E731
    return main, by, [round(float(v), 4) for v in (s ** 2 / (s ** 2).sum())[:3]]


def one(args, meta, m, sort, name, device):
    """Everything the page needs of one hidden vector."""
    clouds = {}
    eps, names = V.load(args.folder, m, pick=lambda s: sort != "eyes" or m == "g05_mid" or s < 50)
    if {split_of(e["seed"]) for e in eps} < {"train", "test"}:
        return
    size = eps[0]["parts"][0].shape[1]
    train = [e for e in eps if split_of(e["seed"]) == "train" and e["seed"] < V.LONG]
    if sort == "eyes":
        V.reduce(eps, train)
        for e in eps:
            e["h"] = e["x"]
    else:
        for e in eps:
            e["h"] = e["parts"][0]
    main_view, by, share = views(eps, names, 16, device)
    fit = np.concatenate([e["h"][::2] for e in train])
    y, held = np.concatenate([e["y"][::2] for e in train]), np.concatenate([e["held"][::2] for e in train])
    read = V.readers(fit, y.T, [held] * 4 + [np.ones(len(fit), bool)], device)
    meta["models"].append(dict(id=m, sort=sort, name=name, size=int(size), share=share, robots=names["robot"]))
    store, cloud = {}, []
    for e in eps:
        if split_of(e["seed"]) != "test":
            continue
        if sort == "eyes" and e["seed"] in (4, 9, 14, 19, 24, 29, 34, 39, 44, 49):
            cloud.append(dict(robot=e["robot"], p=np.round(main_view(e["h"])[::4, :3], 3).tolist(), skill=[r["skill"] for r in e["rows"][::4]], start=[r.get(QUESTIONS[3], "0") for r in e["rows"][::4]]))
        if e["seed"] not in args.tasks:
            continue
        key = f"{e['robot']}_{e['seed']:04d}"
        says = read(e["h"])
        store[key] = dict(main=packed(main_view(e["h"])), by={q: packed(by(q, e["h"])) for q in (QUESTIONS[2], QUESTIONS[3], "skill")},
                          says={q: [names[q][min(int(v), len(names[q]) - 1)] for v in s] for q, s in zip((*QUESTIONS, "skill"), says) if q in (QUESTIONS[2], QUESTIONS[3])})
        if key not in meta["episodes"]:
            facts = json.loads((e["folder"] / "facts.json").read_text())
            if (e["folder"] / "video.mp4").exists():
                shutil.copy(e["folder"] / "video.mp4", args.out / "videos" / f"{key}.mp4")
            meta["episodes"][key] = dict(robot=e["robot"], seed=e["seed"], success=facts["success"], skill=[r["skill"] for r in e["rows"]], prompt=[r["prompt"] for r in e["rows"]],
                                         true={q: [r.get(q, "0") for r in e["rows"]] for q in QUESTIONS})
    (args.out / "vectors" / f"{m}.json").write_text(json.dumps(store, separators=(",", ":")))
    if cloud:
        unit = max(np.quantile(np.abs(np.concatenate([c["p"] for c in cloud])), 0.995), 1e-6)
        for c in cloud:
            c["p"] = np.round(np.clip(np.array(c["p"]) / unit, -1.3, 1.3), 3).tolist()
        clouds[m] = cloud
    print(m, len(eps), "episodes", len(store), "shown", flush=True)
    (args.out / f"part_{m}.json").write_text(json.dumps(dict(model=meta["models"][0], episodes=meta["episodes"], clouds=clouds)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--main", required=True, help="the input the variants were trained on")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", type=int, nargs="+", default=[4, 9, 14, 19, 24, 29])
    p.add_argument("--results", type=Path)
    p.add_argument("--best", default="gru", help="the kind the page opens with")
    p.add_argument("--inputs", type=Path, help="results of the same memory on other inputs")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--only", help=argparse.SUPPRESS)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for d in ("vectors", "videos"):
        (args.out / d).mkdir(parents=True, exist_ok=True)
    table = results(args.results or args.folder / "variants.jsonl")
    meta = dict(main=args.main, table=table, inputs=results(args.inputs) if args.inputs else [], best=args.best, models=[], episodes={}, tests=dict(zip(("taps_red", "taps_blue", "in_play", "start"), QUESTIONS)))
    todo = [(k, "eyes", n) for k, n in EYES.items()] + [("mem-" + k, "memory", V.KINDS[k]) for k in V.KINDS]
    if args.only:
        one(args, meta, *next(t for t in todo if t[0] == args.only), device)
        return
    jobs = [subprocess.Popen([sys.executable, __file__, *sys.argv[1:], "--only", m]) for m, _, _ in todo[:args.jobs]]
    for m, _, _ in todo[args.jobs:]:
        while all(j.poll() is None for j in jobs[-args.jobs:]):
            time.sleep(0.2)
        jobs = [j for j in jobs if j.poll() is None or j.returncode] + [subprocess.Popen([sys.executable, __file__, *sys.argv[1:], "--only", m])]
    assert not any(j.wait() for j in jobs), "a part failed"
    clouds = {}
    for m, _, _ in todo:
        part = args.out / f"part_{m}.json"
        if part.exists():
            p = json.loads(part.read_text())
            meta["models"].append(p["model"])
            meta["episodes"] |= p["episodes"]
            clouds |= p["clouds"]
            part.unlink()
    (args.out / "clouds.json").write_text(json.dumps(clouds, separators=(",", ":")))
    (args.out / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))
    shutil.copy(Path(__file__).parent / "compare.html", args.out / "index.html")
    print("page:", args.out / "index.html", len(meta["episodes"]), "episodes", len(meta["models"]), "models")


if __name__ == "__main__":
    main()
