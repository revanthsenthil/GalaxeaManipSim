"""How far the small shifts of the objects tell the answers of the memory tasks, in recordings made before 2026-12-28 (see tasks.py).

  python clue.py tasks                                      from the nine shifts alone, without any recording: old and new stream
  python clue.py input runs/latent --new runs/latent-fresh        a GRU looks for the shifts in objects+touch, at every point of the task
  python clue.py input runs/latent-fresh --new runs/latent-fresh        the same after scramble.py
  python clue.py pictures runs/latent --new runs/latent-fresh        whether the features of picture encoders show the shifts

input: the part of the old shifts that the answers do not fix already. Without that, a net that counts the red taps would seem to see the mat's
shift. R2 on test episodes: 1 is all of it, 0 or less is nothing. --new: where scramble.py wrote down the old and the new shifts.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from memory import QUESTIONS, split_of
from tasks import HOMES, remember

THINGS = [f"{o} {a}" for o in ("mat", "red", "blue") for a in ("x", "y")]


def shift_of(seed):
    return np.random.default_rng(seed).uniform(-1, 1, 9)                                  # mat, red, blue: x, y, turn


def answers(facts):
    return dict(taps_red=[f["taps"]["red cube"] for f in facts], taps_blue=[f["taps"]["blue cube"] for f in facts],
                in_play=[int(f["moved"] == "red cube") for f in facts], start=[list(HOMES).index(f["home"][f["moved"]]) for f in facts])


def tasks(n=24000, fit=16000):
    from sklearn.ensemble import HistGradientBoostingClassifier as Trees
    x = np.array([shift_of(s) for s in range(1, n)])
    for old in (True, False):
        for q, y in answers([remember(s, "yam", old=old)["facts"] for s in range(1, n)]).items():
            y = np.array(y)
            right = {k: (Trees(max_iter=60, early_stopping=False).fit(x[:fit, c], y[:fit]).predict(x[fit:, c]) == y[fit:]).mean()
                     for k, c in (("all nine", list(range(9))), ("mat", [0, 1, 2]), ("cubes", list(range(3, 9))))}
            print("old" if old else "new", q, f"usual {(y[fit:] == np.bincount(y[:fit]).argmax()).mean():.3f}", {k: round(float(v), 3) for k, v in right.items()}, flush=True)


def load_input(folder, new):
    import variants as V
    from methods import align, phase_of
    eps, names = V.load(folder, "objects+touch", pick=lambda s: s < V.LONG)
    V.reduce(eps, [e for e in eps if split_of(e["seed"]) == "train"])
    mean = {}
    key = lambda f: (f["taps"]["red cube"], f["home"]["red cube"], f["home"]["blue cube"])  # noqa: E731
    for s in range(100000, 130000):
        mean.setdefault(key(remember(s, "yam", old=True)["facts"]), []).append(shift_of(s)[[0, 1, 3, 4, 6, 7]])
    mean = {k: np.mean(v, 0) for k, v in mean.items()}
    for e in eps:
        z = np.load(new / e["folder"].parent.name / e["folder"].name / "shared.npz")
        old = z["old"][[2, 0, 1]].ravel() * 100 - mean[key(remember(e["seed"], "yam", old=True)["facts"])]
        e["want"] = np.concatenate([old, z["new"][[2, 0, 1]].ravel() * 100])
        e["bin"] = align(np.array([phase_of(r["within"]) for r in e["rows"]]))
    return eps


def look(folder, new, runs=3, steps=1500):
    import torch
    import variants as V
    from methods import PHASES, STARTS
    from torch import nn
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.06)
    eps = load_input(folder, new)
    split = {k: [e for e in eps if split_of(e["seed"]) == k] for k in ("train", "valid", "test")}

    def ready(part):
        b = V.batch(part, device)
        return b["x"], torch.tensor(np.array([e["want"] for e in part]), dtype=torch.float32, device=device)[:, None], b["real"]

    class Net(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.a, self.b, self.c = nn.Sequential(nn.Linear(dim, 128), nn.GELU()), nn.GRU(128, 128, batch_first=True), nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 12))

        def forward(self, x):
            z = self.a(x)
            return self.c(torch.cat([z, self.b(z)[0]], -1))
    data, said = {k: ready(v) for k, v in split.items()}, []
    for run in range(runs):
        torch.manual_seed(run)
        rng, net, best = np.random.default_rng(run), Net(eps[0]["x"].shape[1]).to(device), np.inf
        opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps)
        off = lambda x, y, real: ((net(x) - y) ** 2).mean(-1)[real].mean()  # noqa: E731, B023
        for i in range(1, steps + 1):
            pick = torch.as_tensor(rng.choice(len(split["train"]), 32, replace=False), device=device)
            loss = off(*(a[pick] for a in data["train"]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
            if i % 100 == 0:
                with torch.no_grad():
                    now = float(off(*data["valid"]))
                if now < best:
                    best, kept = now, {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(kept)
        with torch.no_grad():
            said.append(net(data["test"][0]).cpu().numpy())
    said, want, middle = np.mean(said, 0), np.array([e["want"] for e in split["test"]]), np.mean([e["want"] for e in split["train"]], 0)
    for i, (name, _) in enumerate(PHASES):
        here = [(e["bin"] >= STARTS[i]) & (e["bin"] < STARTS[i + 1]) for e in split["test"]]
        ok = [h.any() for h in here]
        guess = np.array([p[:len(h)][h].mean(0) for p, h in zip(said, here) if h.any()])
        r2 = 1 - ((guess - want[ok]) ** 2).sum(0) / ((want[ok] - middle) ** 2).sum(0)
        print(f"{name:12s}", "old", dict(zip(THINGS, r2[:6].round(2).tolist())), "new", dict(zip(THINGS, r2[6:].round(2).tolist())), flush=True)


def pictures(folder, new):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegressionCV, RidgeCV
    from sklearn.preprocessing import StandardScaler
    for m in ("resnet18", "dinosiglip", "openvla", "smolvla", "pi05", "qwen3vl"):
        rows = []
        for ep in sorted(folder.glob("*/*")):
            file = ep / f"latent_{m}@shared.npy"
            if int(ep.name) < 1000 and file.exists() and (new / ep.parent.name / ep.name / "shared.npz").exists():
                last = json.loads((ep / "facts.json").read_text())["rows"][-1]
                rows.append((np.load(file, mmap_mode="r")[:4].astype(np.float32).mean(0), np.load(new / ep.parent.name / ep.name / "shared.npz")["old"][2] * 100,
                             int(last.get(QUESTIONS[0], 0)), int(last.get(QUESTIONS[1], 0)), split_of(int(ep.name)) != "test", ep.parent.name))
        a, shift, red, blue, fit, robot = (np.array(v) for v in zip(*rows))
        ok = np.isfinite(a).all(1) & np.array([((robot == r) & fit).any() for r in robot])
        a, shift, red, blue, fit, robot = (v[ok] for v in (a, shift, red, blue, fit, robot))
        for r in np.unique(robot):
            a[robot == r] -= a[(robot == r) & fit].mean(0)
        a = StandardScaler().fit(a[fit]).transform(a)
        a = PCA(min(200, fit.sum() - 1)).fit(a[fit]).transform(a)
        a /= a[fit].std()
        off = RidgeCV(np.logspace(-2, 5, 15)).fit(a[fit], shift[fit]).predict(a[~fit]) - shift[~fit]
        r2 = 1 - (off ** 2).sum(0) / ((shift[~fit] - shift[fit].mean(0)) ** 2).sum(0)
        read = {q: (round(float((LogisticRegressionCV(Cs=np.logspace(-4, 1, 6), max_iter=300).fit(a[fit], y[fit]).predict(a[~fit]) == y[~fit]).mean()), 2),
                    round(float((y[~fit] == np.bincount(y[fit]).argmax()).mean()), 2)) for q, y in (("red taps", red), ("blue taps", blue))}
        print(f"{m:10s} fitted on {fit.sum()}, tested on {(~fit).sum()}. Mat's shift, R2: x {r2[0]:.2f}, y {r2[1]:.2f}. At the first pictures (right, usual):", read, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("tasks", "input", "pictures"))
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--new", type=Path)
    args = p.parse_args()
    tasks() if args.what == "tasks" else {"input": look, "pictures": pictures}[args.what](args.folder, args.new)
