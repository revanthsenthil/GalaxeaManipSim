"""X-Mem's memory layers, run over whole episodes, and what can be read out of each hidden vector.

The layers are those of the November X-Mem history study (attention and fast weights, 64 wide, on ResNet-18 vectors), which read
three frames. Here they read the whole past, so they are trained again on the recorded simulator episodes: at every moment
they must answer how often each object was tapped, what is in play and where it started, and also which skill is running, which
teaches them to notice what they have to count. `now` is the same network without a
memory. A linear probe, fitted on training episodes and scored on others, then says what each hidden vector holds.

  python memory.py runs/latent --features resnet18 [--without ur5] [--seed 0]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

KINDS = ("now", "gru", "attention", "fastweights")
QUESTIONS = ("taps on the red cube", "taps on the blue cube", "object in play", "where it started")


class Memory(nn.Module):
    def __init__(self, kind, dim, answers, hidden=64):
        super().__init__()
        self.kind, self.hidden = kind, hidden
        self.project = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.3), nn.Linear(dim, hidden), nn.GELU())
        self.query = nn.Linear(hidden, hidden)
        if kind == "gru":
            self.recurrent = nn.GRU(hidden, hidden, batch_first=True)
        if kind == "attention":
            self.clock = nn.Linear(16, hidden)
            self.attention = nn.MultiheadAttention(hidden, 4, batch_first=True)
        if kind == "fastweights":
            self.key, self.value = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
            self.write_gate, self.forget_gate = nn.Linear(hidden, 1), nn.Linear(hidden, 1)
            nn.init.constant_(self.forget_gate.bias, 4.0)  # keep by default: an episode is a hundred writes, not three
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, n)) for n in answers)

    def forward(self, x):
        """x [episodes, time, dim] -> what the memory gives at each time [episodes, time, hidden], and the answers."""
        z = self.project(x)
        read = self.look_back(z)
        return read, [h(torch.cat([z, read], -1)) for h in self.heads]

    def look_back(self, z):
        n, length, _ = z.shape
        if self.kind == "now":
            read = z
        elif self.kind == "gru":
            read = self.recurrent(z)[0]
        elif self.kind == "attention":
            t = torch.arange(length, device=z.device)[:, None] / 2 ** torch.arange(1, 9, device=z.device)
            timed = z + self.clock(torch.cat([t.sin(), t.cos()], -1))
            later = torch.ones(length, length, dtype=bool, device=z.device).triu(1)
            read = self.attention(self.query(timed), timed, timed, attn_mask=later, need_weights=False)[0]
        else:
            key, value, q = F.normalize(self.key(z), dim=-1), self.value(z), F.normalize(self.query(z), dim=-1)
            write, keep = self.write_gate(z).sigmoid(), self.forget_gate(z).sigmoid()
            read = recall(key, value, q, write[..., 0], keep[..., 0])
        return read


def recall_by_steps(key, value, q, write, keep):
    """What fast weights are: a matrix that fades by `keep`, gets write * value key' added, and is read with q."""
    state, reads = key.new_zeros(len(key), key.shape[-1], key.shape[-1]), []
    for t in range(key.shape[1]):
        state = keep[:, t, None, None] * state + write[:, t, None, None] * value[:, t, :, None] * key[:, t, None, :]
        reads.append((state @ q[:, t, :, None])[..., 0])
    return torch.stack(reads, 1)


def recall(key, value, q, write, keep):
    """The same numbers at once: attention over the past, where moment s weighs write_s (key_s . q_t) times all fading since."""
    faded = keep.clamp_min(1e-6).log().cumsum(1)
    weight = (faded[:, :, None] - faded[:, None, :]).tril().exp().tril() * write[:, None, :] * (q @ key.transpose(1, 2))
    return weight @ value


def load(folder, features):
    """Every recorded episode: vectors, answers as class numbers, and who and when."""
    eps = []
    for path in sorted(Path(folder).rglob("facts.json")):
        facts, file = json.loads(path.read_text()), path.parent / f"latent_{features}.npy"
        if file.exists():
            eps.append(dict(folder=path.parent, robot=facts["robot"], task=facts["task"], seed=int(path.parent.name), rows=facts["rows"], success=facts["success"], x=np.load(file).astype(np.float32)))
    names = {q: sorted({r.get(q, "0") for e in eps for r in e["rows"]}) for q in (*QUESTIONS, "skill")}
    for e in eps:
        e["y"] = np.array([[names[q].index(r.get(q, "0")) for q in names] for r in e["rows"]])
    names.pop("skill")
    return eps, names


def batch(eps, device, key="x"):
    size = max(len(e[key]) for e in eps)
    x = torch.zeros(len(eps), size, eps[0][key].shape[1])
    y = torch.full((len(eps), size, eps[0]["y"].shape[1]), -100)
    for i, e in enumerate(eps):
        x[i, :len(e[key])], y[i, :len(e[key])] = torch.from_numpy(e[key]), torch.from_numpy(e["y"])
    return x.to(device), y.to(device)


def fit(kind, train, valid, answers, seed, device, steps=1500):
    """Trained on `train`, stopped where `valid` is best. Neither holds the test episodes."""
    torch.manual_seed(seed)
    net = Memory(kind, train[0]["x"].shape[1], answers).to(device)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
    rng, best, kept = np.random.default_rng(seed), np.inf, None
    (tx, ty), (vx, vy) = batch(train, device), batch(valid, device)
    loss_of = lambda out, y: sum(F.cross_entropy(o.flatten(0, 1), y[..., i].flatten()) for i, o in enumerate(out))  # noqa: E731
    for step in range(1, steps + 1):
        i = torch.as_tensor(rng.choice(len(train), min(16, len(train)), replace=False), device=device)
        x, y = tx[i], ty[i]
        loss = loss_of(net(x)[1], y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            net.eval()
            with torch.no_grad():
                now = float(loss_of(net(vx)[1], vy))
            net.train()
            if now < best:
                best, kept, at = now, {k: v.clone() for k, v in net.state_dict().items()}, step
    net.load_state_dict(kept)
    return net.eval(), dict(valid_loss=round(best, 4), step=at)


def split_of(seed):
    """The same seed is the same task on every robot, so a test task is new for all of them."""
    return "test" if seed % 5 == 4 else "valid" if seed % 5 == 3 else "train"


def in_play(e):
    return np.array([r["object in play"] != "none yet" for r in e["rows"]])


def probe(train, test, key, device, l2=1e-2, when=in_play):
    """Linear readout from single vectors: share right on test episodes for each question, counted while an object is in play
    (tapping is then over and the object has left its place). usual: always giving the most common training answer.
    Returns the scores, and per question the weights to read any vector with: answer = argmax((x - mean) / sd @ w + b)."""
    pick = lambda eps: [(e[key][m], e["y"][m]) for e in eps for m in [when(e)]]  # noqa: E731
    (a, b), (c, d) = (tuple(np.concatenate(v) for v in zip(*pick(eps))) for eps in (train, test))
    mean, sd = a.mean(0), a.std(0) + 1e-4
    a, c = (torch.tensor((v - mean) / sd / a.shape[1] ** 0.5, dtype=torch.float32, device=device) for v in (a, c))
    out, readers = {}, {}
    for i, q in enumerate(QUESTIONS):
        y, w = torch.tensor(b[:, i], device=device), torch.zeros(a.shape[1] + 1, int(max(b[:, i].max(), d[:, i].max())) + 1, device=device, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(a @ w[:-1] + w[-1], y) + l2 / a.shape[1] * (w[:-1] ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        whose = np.concatenate([np.full(int(when(e).sum()), e["seed"]) for e in test])  # which task each moment is from
        with torch.no_grad():
            right = ((c @ w[:-1] + w[-1]).argmax(1).cpu().numpy() == d[:, i])
        usual = np.bincount(b[:, i]).argmax()
        per = np.array([right[whose == s].mean() for s in np.unique(whose)])  # tasks, not moments, are what is independent
        spread = np.random.default_rng(0).choice(per, (2000, len(per))).mean(1)
        out[q] = dict(right=round(float(per.mean()), 3), low=round(float(np.quantile(spread, 0.025)), 3), high=round(float(np.quantile(spread, 0.975)), 3),
                      tasks=len(per), usual=round(float(np.mean([(d[whose == s, i] == usual).mean() for s in np.unique(whose)])), 3))
        full = w.detach().cpu().numpy()
        readers[q] = (mean, sd, full[:-1] / a.shape[1] ** 0.5, full[-1])
    return out, readers


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--features", default="resnet18")
    p.add_argument("--without", help="keep this robot out of training and test on it")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--apply", type=Path, metavar="FOLDER", help="only run the memories trained in this folder over new episodes")
    p.add_argument("--save", action="store_true", help="write each hidden vector next to its episode, for the page")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eps, names = load(args.folder, args.features)
    if args.apply:
        saved = torch.load(args.apply / f"memory_{args.features}.pt", map_location=device, weights_only=True)
        for kind, weights in saved["nets"].items():
            net = Memory(kind, saved["dim"], saved["answers"]).to(device).eval()
            net.load_state_dict(weights)
            for e in eps:
                with torch.no_grad():
                    np.save(e["folder"] / f"latent_{args.features}+{kind}.npy", net(torch.from_numpy(e["x"])[None].to(device))[0][0].cpu().numpy())
        return print("done", len(eps))
    seeds = sorted({e["seed"] for e in eps})
    split = {k: [e for e in eps if split_of(e["seed"]) == k and (args.without is None or (e["robot"] == args.without) == (k == "test"))] for k in ("train", "valid", "test")}
    skills = 1 + max(int(e["y"][:, -1].max()) for e in eps)
    answers, result = [*(len(names[q]) for q in QUESTIONS), skills], dict(features=args.features, without=args.without, seed=args.seed, seeds=len(seeds),
                                                               episodes={k: len(v) for k, v in split.items()}, answers=names, probes={}, training={})
    nets = {}
    result["probes"][args.features] = probe(split["train"], split["test"], "x", device)[0]
    for kind in KINDS:
        net, info = fit(kind, split["train"], split["valid"], answers, args.seed, device)
        for e in eps:
            with torch.no_grad():
                e[kind] = net(torch.from_numpy(e["x"])[None].to(device))[0][0].cpu().numpy()
            if args.save:
                np.save(e["folder"] / f"latent_{args.features}+{kind}.npy", e[kind])
        print(kind, info, flush=True)
        result["training"][kind], result["probes"][kind] = info, probe(split["train"], split["test"], kind, device)[0]
        nets[kind] = net.state_dict()
    if args.save:
        torch.save(dict(nets=nets, dim=eps[0]["x"].shape[1], answers=answers, names=names), args.folder / f"memory_{args.features}.pt")
    name = f"probes_{args.features}{'_without_' + args.without if args.without else ''}_s{args.seed}.json"
    (args.folder / name).write_text(json.dumps(result, indent=1))
    print(name, result["episodes"])
    for k, v in result["probes"].items():
        print(f"{k:12}", "  ".join(f"{q}: {r['right']:.2f} [{r['low']:.2f}-{r['high']:.2f}] (usual {r['usual']:.2f})" for q, r in v.items()))


if __name__ == "__main__":
    main()
