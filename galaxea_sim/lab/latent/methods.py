"""More ways to look inside the hidden vectors, each with a control. Writes methods.json for the page of compare.py.

  python methods.py runs/latent-fresh --out runs/latent-page        (--only time transfer ...: some parts, --cpu: no graphics card)

  time      what a linear reader finds at each point of the task, against readers trained on shuffled answers (Hewitt & Liang 2019)
  transfer  a reader fitted on robot A, used on robot B
  paths     robots seen by separately trained memories, turned onto each other (Haxby 2011, Safaie 2023), against wrong pairs
  retrieval the nearest moment on every other robot (as in XSkill, UniSkill), against a random moment
  alike     similarity of whole spaces: RSA (Kriegeskorte 2008) and debiased linear CKA (Kornblith 2019)
  belief    the reader's probabilities, moment by moment
  slow      where a GRU stands still when its input is frozen (Sussillo & Barak 2013)
  split     how much of the vectors robot, phase and the questions explain, on new tasks (after Kobak 2016)
  maps      PCA, t-SNE, PaCMAP, next to random walks put through the same tools (Shinn 2023)

Readers, axes, rotations and regressions are fitted on training tasks. Numbers and pictures are of test tasks: seeds ending in 4 or 9.
Intervals draw whole test tasks again and again, all robots of a task together, because the same seed is the same task on each robot.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import variants as V
from memory import QUESTIONS, split_of

PHASES = (("tap", 6), ("fetch", 5), ("to the mat", 4), ("hand away", 6), ("bring back", 4), ("done", 2))
STARTS = np.cumsum([0, *(n for _, n in PHASES)])
BINS, SHARED, APART = int(STARTS[-1]), 50, "r1pro"          # seeds below 50: every robot did these tasks
SHORT = ("taps_red", "taps_blue", "in_play", "start")
MEMORIES = [f"mem-{k}" for k in V.KINDS]
INPUT, EYES = "input", ["resnet18@shared", "dinosiglip@shared", "smolvla@shared", "owl@shared"]   # the encoders run on every episode
r3 = lambda a: np.round(np.asarray(a, float), 3).tolist()  # noqa: E731


# ---- data ----
def phase_of(within):
    """Which of the six phases a sample belongs to, from the path of its skill inside the task."""
    last, back = within.split("/")[-1], within.startswith("put_back")
    if within.startswith("repeat"):
        return 0
    if last in ("home", "reach", "grasp"):
        return 3 if back else 1
    if last == "retreat":
        return 5 if back else 3
    return 4 if back else 2


def align(phases):
    """The point of the task of every sample, 0 to BINS - 1: equal shares of each phase, however long it took."""
    phases, out = np.maximum.accumulate(phases), np.zeros(len(phases), int)
    for p, (_, n) in enumerate(PHASES):
        i = np.flatnonzero(phases == p)
        out[i] = STARTS[p] + np.arange(len(i)) * n // max(len(i), 1)
    return out


def prepare(folder, cache, device):
    """Every episode of the short tasks with all its vectors, small enough to keep in one file."""
    file = cache / "episodes.pt"
    if not file.exists():
        eps, names = V.load(folder, "objects+touch", pick=lambda s: s < V.LONG)
        train = [e for e in eps if split_of(e["seed"]) == "train"]
        V.reduce(eps, train)
        for e in eps:
            e["v"] = {INPUT: e["x"], **{m: np.load(e["folder"] / f"latent_{m}.npy").astype(np.float32) for m in MEMORIES}}
            e["bin"] = align(np.array([phase_of(r["within"]) for r in e["rows"]]))
            e["done"] = json.loads((e["folder"] / "facts.json").read_text())["success"]
        for m in EYES:
            have = [e for e in eps if (e["folder"] / f"latent_{m}.npy").exists()]
            raw = {id(e): np.load(e["folder"] / f"latent_{m}.npy").astype(np.float32) for e in have}
            a = np.concatenate([raw[id(e)][::4] for e in have if split_of(e["seed"]) == "train"])
            mean, sd = a.mean(0), a.std(0) + 1e-3
            torch.manual_seed(0)
            axes = torch.pca_lowrank(torch.tensor((a - mean) / sd, device=device), min(64, a.shape[1]), center=False, niter=4)[2].cpu().numpy()
            for e in have:
                e["v"][m] = (raw[id(e)] - mean) / sd @ axes
        for e in eps:
            e["final"] = np.array([names[q].index(e["rows"][-1].get(q, "0")) for q in QUESTIONS])
            e["skills"] = [r["skill"] for r in e["rows"]]
            for k in ("rows", "folder", "moment", "cuts", "who"):
                e.pop(k)
        torch.save((eps, names), file)
    eps, names = torch.load(file, weights_only=False)
    return eps, names


def leak(draws=4000):
    """Before 2026-12-28 remember(seed) in tasks.py and the scene's random shifts in env.py both started numpy's generator from the same seed. The shift of the
    mat to the side (up to 1 cm) then tells the number of taps on the red cube. Share right from that shift alone, for each question."""
    from tasks import HOMES, remember
    shift = np.array([np.random.default_rng(s).uniform(-1, 1, (3, 3)).ravel() for s in range(1, draws)])       # mat, red cube, blue cube: x, y, turn
    facts = [remember(s, "yam", old=True)["facts"] for s in range(1, draws)]
    answers = dict(taps_red=[f["taps"]["red cube"] for f in facts], taps_blue=[f["taps"]["blue cube"] for f in facts], in_play=[int(f["moved"] == "red cube") for f in facts],
                   start=[list(HOMES).index(f["home"][f["moved"]]) for f in facts])
    out = {}
    for q, y in answers.items():
        y, best = np.array(y), []
        for j in range(9):
            cell = np.digitize(shift[:, j], np.linspace(-1, 1, 9)[1:-1])
            half = np.arange(len(y)) % 2 == 0
            guess = np.array([np.bincount(y[half & (cell == c)]).argmax() for c in range(8)])
            best.append(float((guess[cell[~half]] == y[~half]).mean()))
        out[q] = r3([max(best), np.bincount(y).max() / len(y)])
    return out


def left_out(eps, names, cache, device):
    """Nine memories, each trained without one robot. e["alone"] is what the memory that never met robot e saw. Also for all others: net_v."""
    file = cache / "left_out.pt"
    if not file.exists():
        out = {}
        for i, e in enumerate(eps):
            e["who"], e["moment"] = names["robot"].index(e["robot"]), np.zeros(len(e["x"]), int)
        for robot in names["robot"]:
            torch.manual_seed(names["robot"].index(robot))                                  # nine different starts, so nine unrelated sets of axes
            np.random.seed(names["robot"].index(robot))
            net = V.make("gru", eps[0]["x"].shape[1], [*(len(names[q]) for q in QUESTIONS), len(names["skill"])], len(names["robot"])).to(device)
            train, valid = ([e for e in eps if split_of(e["seed"]) == s and e["robot"] != robot] for s in ("train", "valid"))
            net, _ = V.fit(net, train, valid, names["robot"].index(robot), device, 1200)
            V.vectors(net, eps, device)
            out[robot] = [e.pop("h") for e in eps]
            print("left out", robot, flush=True)
        torch.save(out, file)
    for robot, hs in torch.load(file, weights_only=False).items():
        for e, h in zip(eps, hs):
            e["v"][f"no-{robot}"] = h


# ---- tools ----
def read_many(x, y, sizes, l2=1e-2, weight=None):
    """Many separate linear readers at once, the same as variants.readers. x [sets, n, d], y [sets, questions, n], -100: does not count.
    Gives a function: vectors [sets, m, d] -> per question scores [sets, m, answers]."""
    if weight is None:
        weight = torch.ones(x.shape[:2], device=x.device)
    here = (y[:, 0] != -100).float() * (weight > 0)
    n = here.sum(1)[:, None, None].clamp_min(1)
    mean = (x * here[..., None]).sum(1, keepdim=True) / n
    sd = (((x - mean) ** 2 * here[..., None]).sum(1, keepdim=True) / n).sqrt() + 1e-4
    d = x.shape[-1]
    scale = lambda v: (v - mean) / sd / d ** 0.5  # noqa: E731
    a = scale(x)
    w = torch.zeros(len(x), d + 1, sum(sizes), device=x.device, requires_grad=True)
    total = torch.stack([(weight * (y[:, q] != -100)).sum(1).clamp_min(1e-9) for q in range(len(sizes))], 1)
    opt = torch.optim.LBFGS([w], max_iter=300, history_size=20, line_search_fn="strong_wolfe", tolerance_change=1e-10)

    def closure():
        opt.zero_grad()
        out = (a @ w[:, :-1] + w[:, -1:]).split(sizes, -1)
        loss = l2 / d * (w[:, :-1] ** 2).sum()
        for q, o in enumerate(out):
            each = F.cross_entropy(o.flatten(0, 1), y[:, q].flatten(), reduction="none", ignore_index=-100).view(len(x), -1)
            loss = loss + ((each * weight).sum(1) / total[:, q]).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w = w.detach()
    return lambda v: (scale(v) @ w[:, :-1] + w[:, -1:]).split(sizes, -1)


def over_tasks(values, seeds, draws=2000, stat=None):
    """Mean over test tasks and its 95% interval, tasks drawn again and again. values [episodes, ...], nan: not there."""
    values, seeds = np.asarray(values, float), np.asarray(seeds)
    ids = np.unique(seeds)
    had = ~np.isnan(values)
    total = np.stack([np.where(had, values, 0)[seeds == s].sum(0) for s in ids])
    count = np.stack([had[seeds == s].sum(0) for s in ids])
    pick = np.random.default_rng(0).multinomial(len(ids), np.ones(len(ids)) / len(ids), draws).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        many = np.tensordot(pick, total, 1) / np.tensordot(pick, count, 1)
        return total.sum(0) / count.sum(0), np.nanquantile(many, 0.025, 0), np.nanquantile(many, 0.975, 0)


def swap_tasks(seeds, rng):
    """Every task gets another task: the control that keeps everything but which task it was."""
    ids = np.unique(seeds)
    while True:
        to = rng.permutation(ids)
        if len(ids) < 2 or not (to == ids).any():
            return dict(zip(ids.tolist(), to.tolist()))


def points(eps, key):
    """[episodes, BINS, size]: the mean vector at each point of the task, nan where the task has no such phase."""
    out = np.full((len(eps), BINS, eps[0]["v"][key].shape[1]), np.nan, np.float32)
    for i, e in enumerate(eps):
        for b in np.unique(e["bin"]):
            out[i, b] = e["v"][key][e["bin"] == b].mean(0)
    return out


def turn(a, b):
    """The rotation (with mirroring) and one scale that bring a closest to b, both centered: a -> (a - ma) @ q * s + mb."""
    ma, mb = a.mean(0), b.mean(0)
    u, s, vt = np.linalg.svd((a - ma).T @ (b - mb), full_matrices=False)
    scale = s.sum() / ((a - ma) ** 2).sum()
    return lambda x: (x - ma) @ (u @ vt) * scale + mb


def cka(a, b):
    """Debiased linear CKA: 0 on average for unrelated data, however few samples."""
    n = len(a)

    def gram(x):
        k = x @ x.T
        np.fill_diagonal(k, 0)
        return k

    def hsic(k, m):
        return ((k * m).sum() + k.sum() * m.sum() / (n - 1) / (n - 2) - 2 / (n - 2) * (k.sum(0) @ m.sum(0))) / (n * (n - 3))
    k, m = gram((a - a.mean(0)).astype(np.float64)), gram((b - b.mean(0)).astype(np.float64))
    return float(hsic(k, m) / np.sqrt(max(hsic(k, k) * hsic(m, m), 1e-30)))


def ranks(a):
    """Distances (1 - correlation) between all pairs of rows, as centered ranks with length 1: two of them multiplied give Spearman."""
    a = a - a.mean(0)
    a = a - a.mean(1, keepdims=True)
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
    d = (1 - a @ a.T)[np.triu_indices(len(a), 1)]
    r = np.argsort(np.argsort(d, kind="stable"), kind="stable").astype(np.float64)
    r -= r.mean()
    return r / np.linalg.norm(r)


def pacmap(x, seed=0, near=10, steps=(100, 100, 250), device="cpu"):
    """PaCMAP (Wang et al. 2021) in a page: near pairs, middle pairs and far pairs with their weights changing over three stages."""
    rng, n = np.random.default_rng(seed), len(x)
    t = torch.tensor(x - x.mean(0), device=device, dtype=torch.float32)
    d2 = torch.cdist(t, t) ** 2
    order = d2.argsort(1)[:, 1:near + 51]
    sig = d2.gather(1, order[:, 3:6]).sqrt().mean(1).clamp_min(1e-6)
    scaled = d2.gather(1, order) / sig[:, None] / sig[order]
    nb = order.gather(1, scaled.argsort(1)[:, :near])
    me = torch.arange(n, device=device)
    mid = []
    for _ in range(near // 2):
        six = torch.tensor(rng.integers(0, n, (n, 6)), device=device)
        mid.append(six.gather(1, d2.gather(1, six).argsort(1)[:, 1:2]))
    mid, far = torch.cat(mid, 1), torch.tensor(rng.integers(0, n, (n, near * 2)), device=device)
    u, s, _ = torch.linalg.svd(t, full_matrices=False)
    y = (u[:, :2] * s[:2] * 0.01).clone().requires_grad_(True)
    opt = torch.optim.Adam([y], lr=1.0, eps=1e-7)
    for i in range(sum(steps)):
        if i < steps[0]:
            wn, wm, wf = 2.0, 1000 * (1 - i / steps[0]) + 3 * i / steps[0], 1.0
        elif i < steps[0] + steps[1]:
            wn, wm, wf = 3.0, 3.0, 1.0
        else:
            wn, wm, wf = 1.0, 0.0, 1.0
        dist = lambda j: ((y[me][:, None] - y[j]) ** 2).sum(-1) + 1  # noqa: E731
        a, b, c = dist(nb), dist(mid), dist(far)
        loss = wn * (a / (10 + a)).sum() + wm * (b / (10000 + b)).sum() + wf * (1 / (1 + c)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return y.detach().cpu().numpy()


def walk(h, rng):
    """A random walk with the very steps of this path, in random order and random directions back or forth: smooth, and about nothing."""
    d = np.diff(h, axis=0)
    d = d[rng.permutation(len(d))] * rng.choice([-1, 1], (len(d), 1))
    return np.concatenate([np.zeros((1, h.shape[1])), np.cumsum(d, 0)]).astype(np.float32)


def shares(x, k=10):
    s = np.linalg.svd(x - x.mean(0), compute_uv=False) ** 2
    return s[:k] / s.sum()


# ---- the parts ----
class Study:
    def __init__(self, eps, names, device):
        self.eps, self.names, self.device = eps, names, device
        self.train = [e for e in eps if split_of(e["seed"]) == "train"]
        self.test = [e for e in eps if split_of(e["seed"]) == "test"]
        self.sizes = [len(names[q]) for q in QUESTIONS]
        self.robots = names["robot"]
        self.of = {(e["robot"], e["seed"]): e for e in eps}
        self.new = [s for s in range(SHARED) if split_of(s) == "test"]
        self.old = [s for s in range(SHARED) if split_of(s) == "train"]
        self.none = {2: names[QUESTIONS[2]].index("none yet"), 3: names[QUESTIONS[3]].index("none yet")}

    def t(self, a, kind=torch.float32):
        return torch.tensor(np.asarray(a), device=self.device, dtype=kind)

    def time(self, shuffles=20):
        """At each point of the task its own reader, asked for the answers the task will end with."""
        out = dict(phases=[[n, int(k)] for n, k in PHASES], tasks=len({e["seed"] for e in self.test}), episodes=len(self.test), shuffles=shuffles, models={})
        final = np.array([e["final"] for e in self.train])
        ok = lambda f: np.array([f[2] != self.none[2]] * 4)  # noqa: E731  tries in which nothing was ever picked up do not count
        seeds, rng = np.array([e["seed"] for e in self.train]), np.random.default_rng(0)
        whole = {}
        for e in self.train:
            if ok(e["final"]).all():
                whole.setdefault(e["seed"], e["final"])
        labels = [np.where([ok(f) for f in final], final, -100)]
        for _ in range(shuffles):
            to = swap_tasks(np.array(sorted(whole)), rng)
            labels.append(np.array([whole[to[s]] if s in to and ok(f).all() else [-100] * 4 for s, f in zip(seeds, final)]))
        labels, sets = np.stack(labels), 1 + shuffles                                    # [sets, episodes, 4]
        want, who = np.array([e["final"] for e in self.test]), [e["seed"] for e in self.test]
        good = np.array([ok(f).all() for f in want])
        there = np.array([[(e["bin"] == b).any() for b in range(BINS)] for e in self.train])
        usual = np.stack([[np.bincount(final[there[:, b] & (labels[0][:, q] >= 0), q]).argmax() for q in range(4)] for b in range(BINS)])
        for m in (INPUT, *MEMORIES, *EYES):
            have, test = [m in e["v"] for e in self.train], [m in e["v"] for e in self.test]
            row = {q: dict(right=[], low=[], high=[], null=[], null_low=[], null_high=[], usual=[]) for q in SHORT}
            a = points([e for e in self.train if m in e["v"]], m)
            c = points([e for e in self.test if m in e["v"]], m)
            y = labels[:, have]
            for part in np.array_split(np.arange(BINS), 3):
                x = np.repeat(a[:, part].transpose(1, 0, 2), sets, 0)                      # [bins * sets, episodes, d]
                lab = np.tile(y.transpose(0, 2, 1), (len(part), 1, 1))
                gone = np.isnan(x[..., 0])
                lab = np.where(gone[:, None], -100, lab)
                read = read_many(self.t(np.nan_to_num(x)), self.t(lab, torch.long), self.sizes)
                said = read(self.t(np.nan_to_num(np.repeat(c[:, part].transpose(1, 0, 2), sets, 0))))
                for q, o in enumerate(said):
                    hit = (o.argmax(-1).cpu().numpy().reshape(len(part), sets, -1) == want[test][:, q]).astype(float)
                    for i, b in enumerate(part):
                        out_ = np.isnan(c[:, b, 0]) | ~good[test]
                        v = np.where(out_, np.nan, hit[i]).T                                # [episodes, sets]
                        w = np.array(who)[test]
                        mid, lo, hi = over_tasks(v[:, 0], w)
                        null = np.nanmean(v[:, 1:], 0)
                        r = row[SHORT[q]]
                        for k, z in dict(right=mid, low=lo, high=hi, null=null.mean(), null_low=np.quantile(null, 0.025), null_high=np.quantile(null, 0.975),
                                         usual=np.nanmean(np.where(out_, np.nan, want[test][:, q] == usual[b, q]))).items():
                            r[k].append(round(float(z), 3))
            out["models"][m] = row
            print("time", m, {q: (row[q]["right"][0], row[q]["right"][STARTS[3] + 3], row[q]["null"][STARTS[3] + 3], row[q]["usual"][STARTS[3] + 3]) for q in SHORT}, flush=True)
        out["leak"] = leak()
        # the very first picture. A point of the stretched task is a share of its phase, so inside the taps it already gives away how long they will take
        (a, y), (c, z) = ((np.stack([e["v"]["mem-gru"][0] for e in es]), np.stack([e["final"] for e in es])) for es in ([e for e in self.train if ok(e["final"]).all()], [e for e in self.test if ok(e["final"]).all()]))
        said = read_many(self.t(a)[None], self.t(y.T, torch.long)[None], self.sizes)(self.t(c)[None])
        out["first"] = {q: round(float((o[0].argmax(-1).cpu().numpy() == z[:, i]).mean()), 3) for i, (q, o) in enumerate(zip(SHORT, said))}
        return out

    def rows(self, robot, seeds, key, step=1):
        """All moments with a cube in play: vectors, answers, task."""
        es = [self.of[robot, s] for s in seeds if (robot, s) in self.of and key in self.of[robot, s]["v"]]
        pick = [np.flatnonzero(e["held"])[::step] for e in es]
        return np.concatenate([e["v"][key][i] for e, i in zip(es, pick)]), np.concatenate([e["y"][i, :4] for e, i in zip(es, pick)]), np.concatenate([np.full(len(i), e["seed"]) for e, i in zip(es, pick)])

    def fit_robots(self, keys, shuffles=0):
        """One reader per robot (keys: robot -> which vector), from its 30 shared training tasks. Returns read(robot index, vectors) [1 + shuffles, m, 4]."""
        rng, parts = np.random.default_rng(1), [self.rows(r, self.old, keys[r], 2) for r in self.robots]
        answers = {}
        for _, y, s in parts:
            for k in np.unique(s):
                answers.setdefault(int(k), y[s == k][-1])
        swaps = [None] + [swap_tasks(np.array(sorted(answers)), rng) for _ in range(shuffles)]
        n, sets = max(len(p[0]) for p in parts), 1 + shuffles
        x = np.zeros((len(parts) * sets, n, parts[0][0].shape[1]), np.float32)
        y, w = np.full((len(x), 4, n), -100), np.zeros((len(x), n), np.float32)
        for i, (a, b, s) in enumerate(parts):
            for j, to in enumerate(swaps):
                k = i * sets + j
                x[k, :len(a)], w[k, :len(a)] = a, 1
                y[k, :, :len(a)] = (b if to is None else np.array([answers[to[int(v)]] for v in s])).T
        read = read_many(self.t(x), self.t(y, torch.long), self.sizes, weight=self.t(w))

        def use(robot, v):
            all_ = self.t(np.zeros((len(x), len(v), v.shape[1]), np.float32))
            all_[robot * sets:(robot + 1) * sets] = self.t(v)
            return np.stack([o[robot * sets:(robot + 1) * sets].argmax(-1).cpu().numpy() for o in read(all_)], -1)
        return use

    def transfer(self, shuffles=10):
        out, n = dict(robots=self.robots, tasks=len(self.new), shuffles=shuffles, models={}), len(self.robots)
        fair = np.array([r != APART for r in self.robots])
        for name in ("mem-gru", "unseen", "mem-adversarial", "mem-aligned", "mem-hiding", "mem-stems", "mem-attention", "mem-now", INPUT, "dinosiglip@shared"):
            hit = np.full((n, n, len(self.new), 4), np.nan)                                 # reader's robot, read robot, task, question
            null = np.full((n, n, 4), np.nan)
            use = None
            for b, to in enumerate(self.robots):
                if name == "unseen" or use is None:                                          # unseen: the memory never met the robot that is read
                    use = self.fit_robots({r: f"no-{to}" if name == "unseen" else name for r in self.robots}, shuffles)
                x, y, s = self.rows(to, self.new, f"no-{to}" if name == "unseen" else name)
                for a in range(n):
                    said = use(a, x) == y
                    for i, t in enumerate(self.new):
                        if (s == t).any():
                            hit[a, b, i] = said[0][s == t].mean(0)
                    null[a, b] = said[1:].mean((0, 1))
            row = {}
            for q, k in enumerate(SHORT):
                cells = [over_tasks(hit[a, b, :, q], self.new) for a in range(n) for b in range(n)]
                own = np.nanmean(np.stack([hit[a, a, :, q] for a in range(n) if fair[a]]), 0)
                far = np.nanmean(np.stack([hit[a, b, :, q] for a in range(n) for b in range(n) if a != b and fair[a] and fair[b]]), 0)
                off = [(a, b) for a in range(n) for b in range(n) if a != b and fair[a] and fair[b]]
                row[k] = dict(cells=[[r3(c) for c in cells[a * n:(a + 1) * n]] for a in range(n)], same=r3(over_tasks(own, self.new)), other=r3(over_tasks(far, self.new)),
                              gap=r3(over_tasks(own - far, self.new)), null=r3(np.mean([null[a, b, q] for a, b in off])))
            out["models"][name] = row
            print("transfer", name, {k: (v["same"], v["other"], v["null"]) for k, v in row.items()}, flush=True)
        return out

    def paths(self, shuffles=20):
        """Robot b through the memory that never met b. Nine memories with nine unrelated sets of axes, so nothing lines up by itself."""
        robots, rng = self.robots, np.random.default_rng(0)
        get = lambda r, seeds: points([self.of[r, s] for s in seeds], f"no-{r}")  # noqa: E731
        old, new = {r: get(r, self.old) for r in robots}, {r: get(r, self.new) for r in robots}
        use = self.fit_robots({r: f"no-{r}" for r in robots})
        fair, res = [r for r in robots if r != APART], {}

        def both(a, b):
            ok = ~np.isnan(a[..., 0]) & ~np.isnan(b[..., 0])
            return a[ok], b[ok]

        def fits(a, b, flat):
            """Share of b's variation that a gives, per task. flat: what all tasks share at a point of the task is taken out first."""
            if flat:
                ma, mb = np.nanmean(a, 0), np.nanmean(b, 0)
                a, b = a - ma, b - mb
            else:
                b0 = np.nanmean(b, (0, 1))
                a, b = a - b0, b - b0
            ok = ~np.isnan(a[..., 0]) & ~np.isnan(b[..., 0])
            err = np.where(ok, ((a - b) ** 2).sum(-1), 0).sum(1)
            return err, np.where(ok, (b ** 2).sum(-1), 0).sum(1)

        def score(move, a, b):
            x, y, s = self.rows(robots[a], self.new, f"no-{robots[a]}")
            hit = use(b, move(x).astype(np.float32))[0] == y
            moved = move(new[robots[a]].reshape(-1, x.shape[1])).reshape(new[robots[a]].shape)
            return np.stack([hit[s == t].mean(0) for t in self.new]), fits(moved, new[robots[b]], False), fits(moved, new[robots[b]], True)
        kinds = dict(before=[], turned=[], wrong=[])
        pairs = [(robots.index(a), robots.index(b)) for a in fair for b in fair if a != b]
        for a, b in pairs:
            ra, rb = robots[a], robots[b]
            kinds["before"].append(score(lambda x: x, a, b))
            kinds["turned"].append(score(turn(*both(old[ra], old[rb])), a, b))
            many = []
            for _ in range(shuffles // 4):
                to = swap_tasks(np.arange(len(self.old)), rng)
                many.append(score(turn(*both(old[ra][[to[i] for i in range(len(to))]], old[rb])), a, b))
            kinds["wrong"].append((np.mean([m[0] for m in many], 0), *(tuple(np.mean([m[k][j] for m in many], 0) for j in (0, 1)) for k in (1, 2))))
        for k, rows in kinds.items():
            hit = np.mean([r[0] for r in rows], 0)                                          # [tasks, 4]
            res[k] = {q: r3(over_tasks(hit[:, i], self.new)) for i, q in enumerate(SHORT)}
            for name, j in (("fit", 1), ("fit_task", 2)):
                err, var = (np.sum([r[j][z] for r in rows], 0) for z in (0, 1))
                pick = np.random.default_rng(0).multinomial(len(err), np.ones(len(err)) / len(err), 2000)
                many = 1 - pick @ err / (pick @ var)
                res[k][name] = r3([1 - err.sum() / var.sum(), np.quantile(many, 0.025), np.quantile(many, 0.975)])
        # canonical correlations (as in Safaie 2023): ten main directions each, axes from training tasks, correlation on test tasks
        def cca(a, b, a2, b2, k=10):
            (a, b), (a2, b2) = both(a, b), both(a2, b2)
            out = []
            for x, x2 in ((a, a2), (b, b2)):
                m = x.mean(0)
                u, s, vt = np.linalg.svd(x - m, full_matrices=False)
                out += [u[:, :k], (x2 - m) @ vt[:k].T / s[:k]]
            u, _, vt = np.linalg.svd(out[0].T @ out[2])
            p, q = out[1] @ u, out[3] @ vt.T
            return [float(np.corrcoef(p[:, i], q[:, i])[0, 1]) for i in range(4)]
        res["cca"], res["cca_wrong"] = [], []
        for a, b in pairs:
            ra, rb, to = robots[a], robots[b], swap_tasks(np.arange(len(self.old)), rng)
            res["cca"].append(cca(old[ra], old[rb], new[ra], new[rb]))
            t2 = swap_tasks(np.arange(len(self.new)), rng)
            res["cca_wrong"].append(cca(old[ra][[to[i] for i in range(len(to))]], old[rb], new[ra][[t2[i] for i in range(len(t2))]], new[rb]))
        res["cca"], res["cca_wrong"] = r3(np.mean(res["cca"], 0)), r3(np.mean(res["cca_wrong"], 0))
        # what the page draws: all robots in the space of the YAM pair, along the directions that tell its starting places apart
        ref = "yam"
        x, y, _ = self.rows(ref, self.old, f"no-{ref}")
        mean = x.mean(0)
        mid = np.stack([x[y[:, 3] == k].mean(0) for k in np.unique(y[:, 3])])
        axes = np.linalg.svd(mid - mid.mean(0), full_matrices=False)[2][:2]
        left = x - mean - (x - mean) @ axes.T @ axes
        axes = np.concatenate([axes, np.linalg.svd(left, full_matrices=False)[2][:1]])
        unit = np.abs((new[ref].reshape(-1, x.shape[1]) - mean) @ axes.T)
        unit = np.nanquantile(unit, 0.98)
        draw, to = {}, swap_tasks(np.arange(len(self.old)), np.random.default_rng(3))
        for r in robots:
            a, b = old[r], old[ref]
            moves = dict(before=lambda v: v, turned=turn(*both(a, b)) if r != ref else (lambda v: v), wrong=turn(*both(a[[to[i] for i in range(len(to))]], b)) if r != ref else (lambda v: v))
            draw[r] = {k: [[None if np.isnan(p[0]) else r3(np.clip(p, -2, 2)) for p in ((f(e) - mean) @ axes.T / unit)] for e in new[r]] for k, f in moves.items()}
        res |= dict(tasks=self.new, pairs=len(pairs), shuffles=shuffles // 4, draw=draw, ref=ref,
                    start={str(s): next(self.names[QUESTIONS[3]][self.of[r, s]["final"][3]] for r in robots if self.of[r, s]["done"]) for s in self.new})
        print("paths", {k: res[k] for k in ("before", "turned", "wrong", "cca", "cca_wrong")}, flush=True)
        return res

    def retrieval(self, keep=16):
        """For every moment of a test task, the nearest moment on each other robot, by cosine in the 16 main directions the page holds.
        library: searched among the training tasks, so it is always another task."""
        out = dict(models={}, tasks=len(self.new))
        for m in ("mem-gru", "mem-adversarial", "mem-aligned", "mem-prototypes", "mem-now", "resnet18@shared", "dinosiglip@shared", "owl@shared"):
            a = np.concatenate([e["v"][m][::2] for e in self.train if m in e["v"]])
            mean = a.mean(0)
            axes = np.linalg.eigh(np.cov((a - mean).T))[1][:, ::-1][:, :keep]
            def stack(seeds):
                es = [self.of[r, s] for r in self.robots if r != APART for s in seeds if m in self.of[r, s]["v"]]
                v = np.concatenate([(e["v"][m][::2] - mean) @ axes for e in es])
                y, held, bins = (np.concatenate([e[k][::2] for e in es]) for k in ("y", "held", "bin"))
                who, seed = (np.concatenate([np.full(len(e["held"][::2]), k) for e, k in zip(es, z)]) for z in ([self.robots.index(e["robot"]) for e in es], [e["seed"] for e in es]))
                return v / np.linalg.norm(v, axis=1, keepdims=True), y, held, bins, who, seed
            v, y, held, bins, who, seed = stack(self.new)
            row = {}
            for how in ("library", "any"):                                                   # library: the training tasks. any: the test tasks, the same one too
                v2, y2, _, bins2, who2, _ = stack(self.old if how == "library" else self.new)
                hits, chance, phase, mine = [], [], [], []
                for r in np.unique(who):
                    me, to = np.flatnonzero(who != r), who2 == r
                    near = (v[me] @ v2[to].T).argmax(1)
                    same = y[me][:, None] == y2[to][None]                                    # [mine, theirs, 5]
                    hits.append(same[np.arange(len(me)), near])
                    chance.append(same.mean(1))
                    w = (bins[me][:, None] == bins2[to][None])[..., None]
                    n = w.sum(1)
                    phase.append(np.where(n > 0, (same & w).sum(1) / np.maximum(n, 1), np.nan))
                    mine.append(me)
                me = np.concatenate(mine)
                row[how] = {}
                for q, k in enumerate((*SHORT, "skill")):
                    use = held[me] if k != "skill" else np.ones(len(me), bool)
                    row[how][k] = {n: r3(over_tasks(np.concatenate(z)[use, q], seed[me][use])) for n, z in (("right", hits), ("chance", chance), ("phase", phase))}
            out["models"][m] = row
            print("retrieval", m, {k: (v["right"], v["chance"][0], v["phase"][0]) for k, v in row["library"].items()}, flush=True)
        return out

    def alike(self, shuffles=20):
        models, rng = [*MEMORIES, INPUT, *EYES], np.random.default_rng(0)
        out = dict(models=models, robots=self.robots, tasks=len(self.new), shuffles=shuffles, sizes={})

        def flat(p):
            return p - np.nanmean(p, 0)

        def pair(p, q, to=None):
            q = q if to is None else q[[to[i] for i in range(len(q))]]
            ok = ~np.isnan(p[..., 0]) & ~np.isnan(q[..., 0])
            return p[ok], q[ok]
        # models against each other, one robot at a time, then the mean over robots
        n, res = len(models), {}
        for part in ("all", "task"):
            c, s = np.full((len(self.robots), n, n), np.nan), np.full((len(self.robots), n, n), np.nan)
            for i, r in enumerate(self.robots):
                es = [self.of[r, t] for t in self.new]
                p = [points(es, m) for m in models]
                p = [flat(v) if part == "task" else v for v in p]
                ok = ~np.isnan(p[0][..., 0])
                rk = [ranks(v[ok]) for v in p]
                for a in range(n):
                    for b in range(a, n):
                        c[i, a, b] = c[i, b, a] = cka(p[a][ok], p[b][ok])
                        s[i, a, b] = s[i, b, a] = rk[a] @ rk[b]
            for name, z in (("cka", c), ("rsa", s)):
                each = np.random.default_rng(0).integers(0, len(z), (1000, len(z)))
                many = np.stack([z[e].mean(0) for e in each])
                res[f"models_{name}_{part}"] = dict(v=np.round(z.mean(0), 2).tolist(), low=np.round(np.quantile(many, 0.025, 0), 2).tolist(), high=np.round(np.quantile(many, 0.975, 0), 2).tolist())
        # robots against each other inside one model
        res["inside"] = {}
        for m in ("mem-gru", "mem-adversarial", "mem-aligned", "mem-now", INPUT, "resnet18@shared", "dinosiglip@shared", "smolvla@shared"):
            row = {}
            for part in ("all", "task"):
                p = [points([self.of[r, t] for t in self.new], m) for r in self.robots]
                p = [flat(v) if part == "task" else v for v in p]
                k = len(p)
                for name, f in (("cka", cka), ("rsa", lambda a, b: float(ranks(a) @ ranks(b)))):
                    v = np.eye(k)
                    null = []
                    for a in range(k):
                        for b in range(a + 1, k):
                            v[a, b] = v[b, a] = f(*pair(p[a], p[b]))
                            if APART not in (self.robots[a], self.robots[b]):
                                null.append([f(*pair(p[a], p[b], swap_tasks(np.arange(len(self.new)), rng))) for _ in range(max(2, shuffles // 5))])
                    fair = [i for i, r in enumerate(self.robots) if r != APART]
                    off = [v[a, b] for a in fair for b in fair if a < b]
                    # tasks left out one at a time: how much the mean depends on which ten tasks there were
                    jack = []
                    for t in range(len(self.new)):
                        keep = [i for i in range(len(self.new)) if i != t]
                        jack.append(np.mean([f(*pair(p[a][keep], p[b][keep])) for a in fair for b in fair if a < b]))
                    err = np.sqrt((len(jack) - 1) * np.var(jack)) * 1.96
                    row[f"{name}_{part}"] = dict(v=np.round(v, 2).tolist(), mean=r3([np.mean(off), np.mean(off) - err, np.mean(off) + err]), null=r3(np.mean(null)))
            res["inside"][m] = row
            print("alike", m, {k: (v["mean"], v["null"]) for k, v in row.items()}, flush=True)
        return out | res

    def belief(self, shown=(4, 9, 14, 19, 24, 29)):
        """One reader for all moments, 'none yet' included, and how sure it is. Every answer that is being held true at that moment counts."""
        out = dict(names=[self.names[q] for q in QUESTIONS], models={}, episodes={})
        for m in ("mem-gru", "mem-attention", "mem-now"):
            x = np.concatenate([e["v"][m][::2] for e in self.train])
            y = np.concatenate([e["y"][::2, :4] for e in self.train])
            read = read_many(self.t(x)[None], self.t(y.T, torch.long)[None], self.sizes)
            say = lambda e: [o[0].softmax(-1).cpu().numpy() for o in read(self.t(e["v"][m])[None])]  # noqa: E731, B023
            hit, sure, seeds, held = [], [], [], []
            for e in self.test:
                p = say(e)
                hit.append(np.stack([v.argmax(1) == e["y"][:, i] for i, v in enumerate(p)], 1))
                sure.append(np.stack([v.max(1) for v in p], 1))
                seeds.append(np.full(len(e["y"]), e["seed"]))
                held.append(e["held"])
                if e["seed"] in shown:
                    out["episodes"].setdefault(m, {})[f"{e['robot']}_{e['seed']:04d}"] = [np.round(100 * v).astype(int).ravel().tolist() for v in p]
            hit, sure, seeds, held = (np.concatenate(v) for v in (hit, sure, seeds, held))
            row = {}
            for q, k in enumerate(SHORT):
                h, s = hit[held, q], sure[held, q]
                edge = np.linspace(0, 1, 11)
                b = np.clip(np.digitize(s, edge) - 1, 0, 9)
                gap = sum(abs(h[b == i].mean() - s[b == i].mean()) * (b == i).mean() for i in range(10) if (b == i).any())
                row[k] = dict(right=r3(over_tasks(h, seeds[held])), sure_right=r3(over_tasks(np.where(h, s, np.nan), seeds[held])), sure_wrong=r3(over_tasks(np.where(h, np.nan, s), seeds[held])),
                              wrong_and_sure=r3(over_tasks(~h & (s > 0.8), seeds[held])), gap=round(float(gap), 3))
            out["models"][m] = row
            print("belief", m, row, flush=True)
        return out

    def slow(self, file, frozen=8, steps=3000):
        """The recurrent state while the cube lies on the mat and the hand is away, with the input held still."""
        saved = torch.load(file, map_location=self.device, weights_only=False)
        net = V.make("gru", saved["dim"], [*self.sizes, len(saved["names"]["skill"])], len(self.robots)).to(self.device).eval()
        net.load_state_dict(saved["net"])
        gru = net.recurrent
        state = {}
        with torch.no_grad():
            for part, es in (("train", self.train), ("test", self.test)):
                g, z, y, s, size, gap = [], [], [], [], [], 0
                for e in es:
                    a = net.project(self.t(e["x"])[None])
                    h = gru(a)[0]
                    gap = max(gap, float((net.join(torch.cat([a, h], -1))[0] - self.t(e["v"]["mem-gru"])).abs().max()))
                    i = np.flatnonzero((e["bin"] >= STARTS[3] + 1) & (e["bin"] < STARTS[4] - 2) & e["held"])
                    if not len(i):
                        continue
                    size.append(float((h[0, 1:] - h[0, :-1]).norm(dim=-1).median()))
                    i = i[len(i) // 2]
                    g.append(h[0, i])
                    z.append(a[0, i])
                    y.append(e["y"][i, :4])
                    s.append(e["seed"])
                assert gap < 0.05, f"the saved vectors are not from this network: {gap}"
                state[part] = torch.stack(g), torch.stack(z), np.array(y), np.array(s), float(np.median(size))
        (tg, tz, ty, ts, _), (g0, z0, y, seeds, usual_step) = state["train"], state["test"]
        for p in net.parameters():
            p.requires_grad_(False)
        read = read_many(tg[None], self.t(ty.T, torch.long)[None], self.sizes)
        right = lambda g: np.stack([o[0].argmax(-1).cpu().numpy() == y[:, i] for i, o in enumerate(read(g[None]))], 1)  # noqa: E731
        with torch.backends.cudnn.flags(enabled=False):
            move = lambda g, z: gru(z[:, None].contiguous(), g[None].contiguous())[1][0]  # noqa: E731
            pick = np.random.default_rng(0).choice(len(tz), frozen, replace=False)
            res, spread = [], float((tg - tg.mean(0)).norm(dim=-1).mean())
            for z in (z0, *(tz[j][None].expand(len(g0), -1) for j in pick)):              # its own last input, then the same input for all
                g = g0.clone().requires_grad_(True)
                speed = lambda g: (move(g, z) - g).norm(dim=-1)  # noqa: E731, B023
                before = speed(g).detach()
                opt = torch.optim.Adam([g], lr=0.01)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
                for _ in range(steps):
                    loss = (0.5 * speed(g) ** 2).sum()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sched.step()
                g = g.detach()
                after, roll, keep = speed(g).detach(), g0.clone(), {}
                for k in range(1, 301):
                    with torch.no_grad():
                        roll = move(roll, z)
                    if k in (1, 10, 30, 100, 300):
                        keep[k] = right(roll)
                jac = torch.autograd.functional.jacobian(lambda v: move(v, z).sum(0), g, vectorize=True).transpose(0, 1)  # noqa: B023
                near = torch.cdist(tg, g).min(0).values / spread
                res.append(dict(before=before, after=after, g=g, right=right(g), keep=keep, eig=torch.linalg.eigvals(jac).abs().max(-1).values, moved=(g - g0).norm(dim=-1) / spread, near=near,
                                kinds=self.groups(g.cpu().numpy(), 0.05 * spread), roll=roll))
        usual = [np.bincount(ty[:, i]).argmax() for i in range(4)]
        mean, axes = tg.mean(0), None
        m = torch.stack([tg[self.t(ty[:, 3], torch.long) == int(k)].mean(0) for k in np.unique(ty[:, 3])])
        axes = torch.linalg.svd(m - m.mean(0), full_matrices=False)[2][:2]
        view = lambda v: r3(((v - mean) @ axes.T / spread).cpu().numpy())  # noqa: E731
        def told(res):
            cat = lambda k: torch.stack([r[k] for r in res]).cpu().numpy()  # noqa: E731
            every = lambda v: np.mean(v, 0)  # noqa: E731  over the frozen inputs
            return dict(speed_before=r3(np.quantile(cat("before") / usual_step, [0.5, 0.05, 0.95])), speed_after=r3(np.quantile(cat("after") / usual_step, [0.5, 0.05, 0.95])),
                        stopped=round(float((cat("after") < 0.01 * usual_step).mean()), 3), moved=r3(np.quantile(cat("moved"), [0.5, 0.05, 0.95])),
                        near=r3(np.quantile(cat("near"), [0.5, 0.05, 0.95])), eig=r3(np.quantile(cat("eig"), [0.5, 0.05, 0.95])), kinds=[int(r["kinds"]) for r in res],
                        at_slow=[r3(over_tasks(every([r["right"] for r in res])[:, i], seeds)) for i in range(4)],
                        keep={k: [r3(over_tasks(every([r["keep"][k] for r in res])[:, i], seeds)) for i in range(4)] for k in res[0]["keep"]})
        real = torch.cdist(g0, tg).min(1).values / spread                                     # how far a real test state is from the training states
        out = dict(states=len(g0), frozen=frozen, usual_step=round(usual_step, 3), real_near=r3(np.quantile(real.cpu().numpy(), [0.5, 0.05, 0.95])), **told(res[:1]), same_input=told(res[1:]),
                   usual=r3([(y[:, i] == usual[i]).mean() for i in range(4)]), at_start=[r3(over_tasks(right(g0)[:, i], seeds)) for i in range(4)],
                   draw=dict(start=[self.names[QUESTIONS[3]][v] for v in y[:, 3]], play=[self.names[QUESTIONS[2]][v] for v in y[:, 2]], visited=view(g0), slow=view(res[0]["g"]), roll=view(res[0]["roll"])))
        print("slow", {k: v for k, v in out.items() if k != "draw"}, flush=True)
        return out

    @staticmethod
    def groups(x, reach):
        """How many different points there are, when points closer than reach are the same one."""
        left, n = np.ones(len(x), bool), 0
        while left.any():
            i = np.flatnonzero(left)[0]
            left &= np.linalg.norm(x - x[i], axis=1) > reach
            n += 1
        return n

    def split(self, shuffles=20):
        """Regressions that add one cause after another, fitted on 30 tasks and scored on 10 new ones: an explanation has to carry over."""
        robots = [r for r in self.robots if r != APART]
        whole = {}
        for s in (*self.old, *self.new):
            whole[s] = next((self.of[r, s]["final"] for r in robots if self.of[r, s]["done"]), self.of[robots[0], s]["final"])
        group = np.concatenate([[p] * n for p, (_, n) in enumerate(PHASES)])
        out = dict(steps=["phase", "robot", "robot x phase", "start", "in_play", "taps_red", "taps_blue", "questions x robot"], models={}, shuffles=shuffles)
        rng = np.random.default_rng(0)

        def design(seeds, ok, answers):
            r, s, b = (v.ravel()[ok] for v in np.meshgrid(np.arange(len(robots)), seeds, np.arange(BINS), indexing="ij"))
            hot = lambda v, n: np.eye(n)[v]  # noqa: E731
            f = np.array([answers[t] for t in s])
            qs = [hot(f[:, q] * len(PHASES) + group[b], self.sizes[q] * len(PHASES)) for q in (3, 2, 0, 1)]
            some = np.concatenate([hot(f[:, q] * len(robots) + r, self.sizes[q] * len(robots)) for q in (3, 2, 0, 1)], 1)
            return [hot(b, BINS), hot(r, len(robots)), hot(r * BINS + b, len(robots) * BINS), *qs, some], s
        for m in (*MEMORIES, INPUT, *EYES):
            data = {}
            for part, seeds in (("old", self.old), ("new", self.new)):
                es = [self.of[r, s] for r in robots for s in seeds]
                p = np.stack([points([e], m)[0] if m in e["v"] else np.full((BINS, 64), np.nan, np.float32) for e in es])
                ok = ~np.isnan(p[..., 0]).ravel()
                data[part] = p.reshape(-1, p.shape[-1])[ok], ok, seeds
            mean = data["old"][0].mean(0)
            a, c = data["old"][0] - mean, data["new"][0] - mean

            def errors(answers):
                (x, _), (z, s) = (design(data[k][2], data[k][1], answers) for k in ("old", "new"))
                err = [[(c[s == t] ** 2).sum() for t in self.new]]
                for k in range(1, len(x) + 1):
                    u, v = np.concatenate(x[:k], 1), np.concatenate(z[:k], 1)
                    w = np.linalg.solve(u.T @ u + 3.0 * np.eye(u.shape[1]), u.T @ a)
                    d = ((c - v @ w) ** 2).sum(1)
                    err.append([d[s == t].sum() for t in self.new])
                return np.array(err)                                                          # [1 + steps, tasks]
            err = errors(whole)
            pick = np.random.default_rng(0).multinomial(len(self.new), np.ones(len(self.new)) / len(self.new), 2000)
            many = err @ pick.T
            share, spread = -np.diff(err.sum(1)) / err[0].sum(), -np.diff(many, axis=0) / many[0]
            null = []
            for _ in range(shuffles):
                to = {**swap_tasks(np.array(self.old), rng), **swap_tasks(np.array(self.new), rng)}
                e = errors({s: whole[to[s]] for s in whole})
                null.append((e[3].sum() - e[7].sum()) / e[0].sum())
            asked = -np.diff(many[[3, 7]], axis=0)[0] / many[0]
            out["models"][m] = dict(share=r3(share), low=r3(np.quantile(spread, 0.025, 1)), high=r3(np.quantile(spread, 0.975, 1)), questions=r3([share[3:7].sum(), *np.quantile(asked, [0.025, 0.975])]),
                                    null=r3([np.mean(null), *np.quantile(null, [0.025, 0.975])]))
            print("split", m, dict(zip(out["steps"], r3(share))), "questions", out["models"][m]["questions"], "null", out["models"][m]["null"], flush=True)
        return out

    def maps(self, key="mem-gru"):
        from sklearn.manifold import TSNE
        es = [self.of[r, s] for r in self.robots if r != APART for s in self.new]
        rng = np.random.default_rng(0)
        fit = np.concatenate([e["v"][key][::2] for e in self.train])
        mean = fit.mean(0)
        axes = np.linalg.eigh(np.cov((fit - mean).T))[1][:, ::-1][:, :2]
        real = np.concatenate([e["v"][key][::3] for e in es])
        fake = np.concatenate([walk(e["v"][key], rng)[::3] for e in es])
        held, y, bins = (np.concatenate([e[k][::3] for e in es]) for k in ("held", "y", "bin"))
        seed, who = (np.concatenate([np.full(len(e["held"][::3]), v) for e, v in zip(es, z)]) for z in ([e["seed"] for e in es], [self.robots.index(e["robot"]) for e in es]))

        def agree(p):
            """Of the ten nearest moments on other robots: how many share the starting place, and the phase."""
            d = torch.cdist(self.t(p), self.t(p))
            d[self.t(who)[:, None] == self.t(who)[None]] = 1e9
            near = d.topk(10, largest=False).indices.cpu().numpy()
            group = np.searchsorted(STARTS, bins, side="right")
            a = np.where(held, (y[near, 3] == y[:, 3:4]).mean(1), np.nan)
            return [r3(over_tasks(a, seed)), r3(over_tasks((group[near] == group[:, None]).mean(1), seed))]
        other = who[:, None] != who[None]
        chance = [float(np.mean([(y[other[i], 3] == y[i, 3]).mean() for i in np.flatnonzero(held)])),
                  float(np.mean([(np.searchsorted(STARTS, bins[other[i]], side="right") == np.searchsorted(STARTS, bins[i], side="right")).mean() for i in range(len(y))]))]
        out = dict(points=len(real), chance=r3(chance), full=agree(real), maps={}, model=key,
                   start=[self.names[QUESTIONS[3]][v] for v in y[:, 3]], phase=[int(v) - 1 for v in np.searchsorted(STARTS, bins, side="right")], robot=[self.robots[v] for v in who], seed=seed.tolist())
        start = lambda x: np.linalg.svd(x - x.mean(0), full_matrices=False)  # noqa: E731
        for data, x in (("real", real), ("walk", fake)):
            u, s, _ = start(x)
            made = dict(PCA=(x - mean) @ axes if data == "real" else u[:, :2] * s[:2])
            for p in (10, 30, 100):
                made[f"t-SNE {p}"] = TSNE(perplexity=p, init="pca", learning_rate="auto", random_state=0, n_jobs=2).fit_transform(x)
            made["PaCMAP"] = pacmap(x, device=self.device)
            for k, p in made.items():
                p = p - np.median(p, 0)
                unit = np.quantile(np.abs(p), 0.995)
                out["maps"].setdefault(k, {})[data] = dict(p=np.round(np.clip(p / unit, -1.2, 1.2) * 1000).astype(int).ravel().tolist(), agree=agree(p))
                print("maps", data, k, out["maps"][k][data]["agree"], flush=True)
        # main directions: how much they hold, for the vectors, for random walks with the same steps, for one path alone
        many = [shares(np.concatenate([walk(e["v"][key], np.random.default_rng(100 * k + i))[::3] for i, e in enumerate(es)])) for k in range(20)]
        one, alone = np.mean([shares(e["v"][key]) for e in es], 0), np.mean([shares(walk(e["v"][key], rng)) for e in es], 0)
        i = next(i for i, e in enumerate(es) if e["robot"] == "yam" and e["seed"] == 4)
        waves = {}
        for k, h in (("real", es[i]["v"][key]), ("walk", walk(es[i]["v"][key], np.random.default_rng(5)))):
            u, s, _ = start(h)
            waves[k] = r3((u[:, :3] * s[:3] / s[0] * len(h) ** 0.5).T)
        out |= dict(all=dict(real=r3(shares(real)), walk=r3(np.mean(many, 0)), low=r3(np.quantile(many, 0.025, 0)), high=r3(np.quantile(many, 0.975, 0))), one=dict(real=r3(one), walk=r3(alone)), waves=waves)
        print("maps", out["all"], out["one"], out["full"], out["chance"], flush=True)
        return out


PARTS = ("time", "transfer", "paths", "retrieval", "alike", "belief", "slow", "split", "maps")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", nargs="+", choices=PARTS, default=PARTS)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--memory", type=float, default=2.8, help="GB of the graphics card it may take")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory * 1e9 / torch.cuda.get_device_properties(0).total_memory))
    parts = args.out / "methods-parts"
    parts.mkdir(parents=True, exist_ok=True)
    eps, names = prepare(args.folder, parts, device)
    left_out(eps, names, parts, device)
    study = Study(eps, names, device)
    for k in args.only:
        t0 = time.time()
        got = study.slow(args.folder / "variant_objects+touch_gru.pt") if k == "slow" else getattr(study, k)()
        (parts / f"{k}.json").write_text(json.dumps(got, separators=(",", ":")))
        print("done", k, round(time.time() - t0), "s", flush=True)
        if device == "cuda":
            torch.cuda.empty_cache()
    if all((parts / f"{k}.json").exists() for k in PARTS):
        (args.out / "methods.json").write_text("{" + ",".join(f'"{k}":' + (parts / f"{k}.json").read_text() for k in PARTS) + "}")
        print("wrote", args.out / "methods.json", flush=True)


if __name__ == "__main__":
    main()
