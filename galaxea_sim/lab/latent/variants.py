"""Twelve ways to turn what a robot sees into a hidden vector of 64 numbers, trained and tested alike. See KINDS.

  python variants.py runs/latent --eyes dinosiglip@shared --kinds all                 test: new tasks, robots seen in training
  python variants.py runs/latent --eyes objects+hands --kinds gru --without ur5    test: new tasks on a robot never seen

Eyes: the encoder's name (encode.py), and more inputs joined with +. objects: where OWLv2 sees the cubes and the mat, as places on
the table. hands: where the fingertips are and how they point, from shared.npz. things: the simulator's own object positions, which
no camera gives: an upper limit. tips: hands without the directions. touch: hands as seen from the
objects, see touching(). Writes one line per run to variants.jsonl.

Each vector is judged by simple readers (one linear layer) fitted on training episodes:
  start, taps_red, taps_blue, in_play   memory: right while a cube has been picked up, when the picture does not show it
  skill                                 which small skill is running, all skills counting equally
  robot                                 which robot it is. Lower: the vector says less about the body
  across                                nearest moment on another robot, in another task: is it the same skill?
With --without also few_*: the same after the readers (for stems also its input layer) saw --few episodes of the new robot.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from memory import QUESTIONS, Memory, split_of
from torch import nn

KINDS = dict(
    now="No memory: the current moment only",
    gru="Recurrent memory (GRU), told the answers in training",
    attention="Attention over the whole past, told the answers",
    fastweights="Fast weights: a fading associative memory, told the answers",
    keyframes="Keeps the 8 most useful past moments (as in MemER), told the answers",
    aligned="GRU, plus: the same moment of a task looks the same on every robot (as in time-contrastive networks)",
    adversarial="GRU, plus: a second network must not be able to tell the robot (domain-adversarial training)",
    hiding="GRU, plus: in half of the training episodes one of its inputs is hidden, so that it can do without (modality dropout)",
    stems="GRU, with an own input layer per robot (as in HPT)",
    world="GRU that predicts what will be seen next (as in Dreamer and DINO-WM). Never told the answers",
    actions="Latent actions: codes for what changed (as in LAPA), and a GRU over them. Never told the answers",
    prototypes="Skill prototypes shared by all robots (as in XSkill). Never told the answers")
TOLD = ("now", "gru", "attention", "fastweights", "keyframes", "aligned", "adversarial", "hiding", "stems")
SIZE, KEPT, AHEAD, LONG = 64, 8, (1, 3, 9), 1000
NAMES = dict(zip(QUESTIONS, ("taps_red", "taps_blue", "in_play", "start")))


# ---- data ----
def on_table(u, v, camera=((0.95, -0.95, 0.75), (-0.10, 0.03, 0.05), 48), height=0.02):
    """The point (x, y) of the table, from its middle, seen at shares u, v of the shared camera's picture. camera: SHARED in record.py."""
    eye, look, fov = np.array(camera[0]), np.array(camera[1]), np.tan(np.deg2rad(camera[2]) / 2)
    ahead = (look - eye) / np.linalg.norm(look - eye)
    right = np.cross(ahead, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, ahead)
    ray = ahead + fov * ((2 * np.asarray(u) - 1)[..., None] * right - (2 * np.asarray(v) - 1)[..., None] * up)
    far = (height - eye[2]) / np.minimum(ray[..., 2], -0.05)
    return (eye + far[..., None] * ray)[..., :2]


def objects(found, sure=0.25):
    """OWLv2's boxes [time, 4 things * (score, middle, size)] -> for the two cubes and the mat: seen now, and the last seen place."""
    found = found.reshape(len(found), -1, 5)[:, :3].astype(np.float64)
    seen, at = found[..., 0] > sure, on_table(found[..., 1], found[..., 2]).clip(-0.8, 0.8)
    last = np.maximum.accumulate(np.where(seen, np.arange(len(found))[:, None], -1), 0)
    held = np.where(last[..., None] >= 0, np.take_along_axis(at, np.maximum(last, 0)[..., None], 0), 0.0)
    return np.concatenate([seen[..., None], held], -1).reshape(len(found), -1)


def touching(found, hands, reach=0.12):
    """For the two cubes and the mat: the way from it to the nearest fingertips, which counts less and less beyond 12 cm, how open that
    hand is, and how near it is. Where a robot keeps its idle hands does not show."""
    things, n = objects(found).reshape(len(found), 3, 3), len(hands)
    hands = hands.reshape(n, 2, 11)
    tips = np.where(hands[..., :1] > 0, hands[..., 1:4], 9.0)                                   # [time, 2, 3]
    way = tips[:, None] - np.concatenate([things[..., 1:], np.full((n, 3, 1), 0.02)], -1)[:, :, None]   # [time, things, hands, 3]
    far = np.linalg.norm(way, axis=-1)
    near = far.argmin(-1)
    way, far = np.take_along_axis(way, near[..., None, None], 2)[:, :, 0], far.min(-1)
    weight = np.exp(-(far / reach) ** 2)[..., None]
    opening = np.take_along_axis(hands[..., 10], near, 1)[..., None]
    return np.concatenate([way / reach * weight, opening * weight, weight], -1).reshape(n, -1)


def same_for_all(hands):
    """A gripper turned by half a turn is the same gripper, but its finger axis points the other way. This makes both equal."""
    hands = hands.copy()
    for i in (7, 18):
        x, y, z = hands[:, i:i + 3].T
        hands[:, i:i + 3] = np.stack([x * x - y * y, 2 * x * y, np.abs(z)], 1)
    return hands


def load(folder, eyes, robots=None, pick=lambda seed: True):
    eps, names = [], {}
    for path in sorted(Path(folder).glob("*/*/facts.json")):
        ep, facts = path.parent, json.loads(path.read_text())
        parts = [ep / ("shared.npz" if e in ("hands", "tips", "things") else f"latent_{'owl@shared' if e in ('objects', 'touch') else e}.npy") for e in eyes.split("+")]
        if not pick(int(ep.name)) or (robots and facts["robot"] not in robots) or not all(p.exists() for p in parts) or "objects" not in facts:
            continue
        xs = []
        for e, p in zip(eyes.split("+"), parts):
            if e == "hands":
                xs.append(same_for_all(np.load(p)["hands"]))
            elif e == "tips":
                xs.append(np.load(p)["hands"][:, [0, 1, 2, 3, 10, 11, 12, 13, 14, 21]])
            elif e == "touch":
                xs.append(touching(np.load(p), np.load(ep / "shared.npz")["hands"]))
            elif e == "objects":
                xs.append(objects(np.load(p)))
            elif e == "things":
                order = [facts["objects"].index(o) for o in ("red cube", "blue cube", "red mat")]
                xs.append(np.load(p)["objects"][:, order].reshape(len(facts["rows"]), -1))
            else:
                xs.append(np.load(p).astype(np.float32))
        eps.append(dict(folder=ep, robot=facts["robot"], seed=int(ep.name), rows=facts["rows"], parts=[x.astype(np.float32) for x in xs]))
    for q in (*QUESTIONS, "skill"):
        names[q] = sorted({r.get(q, "0") for e in eps for r in e["rows"]})
    names["robot"] = sorted({e["robot"] for e in eps})
    keys = {}
    for e in eps:
        e["y"] = np.array([[names[q].index(r.get(q, "0")) for q in (*QUESTIONS, "skill")] for r in e["rows"]])
        e["who"] = names["robot"].index(e["robot"])
        e["held"] = e["y"][:, 2] != names[QUESTIONS[2]].index("none yet")
        done = np.cumsum([a["skill"] == "release" and b["skill"] != "release" for a, b in zip([e["rows"][0], *e["rows"]], e["rows"])])
        e["moment"] = np.array([keys.setdefault((e["seed"], int(n), *map(int, y)), len(keys)) for n, y in zip(done, e["y"])])
    return eps, names


def reduce(eps, train, most=256):
    """Every input as main directions of the training episodes with a spread of 1 overall, and all of them side by side."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for e in eps:
        e["x"] = []
    for i in range(len(eps[0]["parts"])):
        a = np.concatenate([e["parts"][i][::3] for e in train])
        mean, sd = a.mean(0), a.std(0) + 1e-3
        if a.shape[1] > most:
            t = torch.tensor((a - mean) / sd, device=device)
            axes = torch.pca_lowrank(t, most, center=False, niter=3)[2]
            scale = (t @ axes).std() * 1.0
            for e in eps:
                e["x"].append(((torch.tensor((e["parts"][i] - mean) / sd, device=device) @ axes) / scale).cpu().numpy())
        else:
            for e in eps:
                e["x"].append((e["parts"][i] - mean) / sd)
    for e in eps:
        e["cuts"] = np.cumsum([0, *(x.shape[1] for x in e["x"])]).tolist()
        e["x"] = np.concatenate(e["x"], 1).astype(np.float32)
        del e["parts"]


def batch(eps, device):
    size = max(len(e["x"]) for e in eps)
    x, y = torch.zeros(len(eps), size, eps[0]["x"].shape[1]), torch.full((len(eps), size, 5), -100)
    moment = torch.full((len(eps), size), -1)
    for i, e in enumerate(eps):
        n = len(e["x"])
        x[i, :n], y[i, :n], moment[i, :n] = torch.from_numpy(e["x"]), torch.from_numpy(e["y"]), torch.from_numpy(e["moment"])
    return dict(x=x.to(device), y=y.to(device), moment=moment.to(device), who=torch.tensor([e["who"] for e in eps], device=device), real=moment.to(device) >= 0)


# ---- the variants ----
class Turned(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, much):
        ctx.much = much
        return x

    @staticmethod
    def backward(ctx, g):
        return -ctx.much * g, None


class Told(Memory):
    """Learns to answer the questions and to name the skill. The extra losses make the variants. The hidden vector joins what is seen
    now with what the memory gives back, for every variant alike."""

    def __init__(self, kind, dim, answers, robots):
        super().__init__(kind if kind in ("now", "attention", "fastweights") else "gru", dim, answers)
        self.variant, self.join = kind, nn.Sequential(nn.Linear(2 * SIZE, SIZE), nn.LayerNorm(SIZE))
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(SIZE, SIZE), nn.GELU(), nn.Linear(SIZE, n)) for n in answers)
        if kind == "keyframes":
            del self.recurrent
            self.clock, self.worth = nn.Linear(16, SIZE), nn.Linear(SIZE, 1)
            self.key, self.value = nn.Linear(SIZE, SIZE), nn.Linear(SIZE, SIZE)
        if kind == "stems":
            self.stems = nn.ModuleList(nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.3), nn.Linear(dim, SIZE), nn.GELU()) for _ in range(robots))
            self.known = nn.Parameter(torch.zeros(robots), requires_grad=False)
        if kind == "adversarial":
            self.guess = nn.Sequential(nn.Linear(SIZE, SIZE), nn.GELU(), nn.Linear(SIZE, robots))

    def look(self, x, who):
        if self.variant != "stems":
            return self.project(x)
        out = torch.stack([s(x) for s in self.stems], 1)                    # [n, robots, time, size]
        mix = F.one_hot(who, len(self.stems)).float()
        fresh = self.known[who] == 0                                        # a robot without a trained stem gets the average of all
        mix[fresh] = self.known / self.known.sum().clamp_min(1)
        return (out * mix[:, :, None, None]).sum(1)

    def latent(self, x, who):
        z = self.look(x, who)
        h = self.join(torch.cat([z, self.keep_best(z) if self.variant == "keyframes" else self.look_back(z)], -1))
        return h, [head(h) for head in self.heads]

    def keep_best(self, z):
        n, length, _ = z.shape
        t = torch.arange(length, device=z.device)[:, None] / 2 ** torch.arange(1, 9, device=z.device)
        timed = z + self.clock(torch.cat([t.sin(), t.cos()], -1))
        worth = self.worth(z)[..., 0]                                       # decided when it is seen, from that moment alone
        match = self.query(z) @ self.key(timed).transpose(1, 2) / SIZE ** 0.5
        past = torch.ones(length, length, dtype=bool, device=z.device).tril()
        rank = worth + (-(-torch.rand_like(worth).clamp_min(1e-9).log()).log() if self.training else 0)  # tries other choices while it learns
        seen = rank[:, None].expand(-1, length, -1).masked_fill(~past, -1e9)
        past = past & (seen >= seen.topk(min(KEPT, length), -1).values[..., -1:])  # at every moment, only the 8 best so far
        match = match + worth[:, None]
        return match.masked_fill(~past, -1e9).softmax(-1) @ self.value(timed)

    def loss(self, b):
        read, said = self.latent(b["x"], b["who"])
        out = sum(F.cross_entropy(o.flatten(0, 1), b["y"][..., i].flatten()) for i, o in enumerate(said))
        real = b["real"]
        if self.variant == "adversarial" and self.training:
            who = b["who"][:, None].expand(-1, read.shape[1])[real]
            out = out + F.cross_entropy(self.guess(Turned.apply(read[real], 0.3)), who)
        if self.variant == "aligned" and self.training:
            v, m, who = F.normalize(read[real], dim=-1), b["moment"][real], b["who"][:, None].expand(-1, read.shape[1])[real]
            pick = torch.randperm(len(v), device=v.device)[:1024]
            v, m, who = v[pick], m[pick], who[pick]
            same, other = m[:, None] == m[None], who[:, None] != who[None]
            has = (same & other).any(1)
            if has.any():
                near = (v @ v.T / 0.1).masked_fill(torch.eye(len(v), dtype=bool, device=v.device), -1e9)
                log = near - near.logsumexp(1, keepdim=True)
                out = out - 0.5 * ((log * (same & other)).sum(1)[has] / (same & other).sum(1)[has]).mean()
        return out


class World(nn.Module):
    """h = GRU(what is seen). Trained to predict what is seen 1, 3 and 9 samples later."""

    def __init__(self, dim):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, SIZE), nn.GELU())
        self.recurrent = nn.GRU(SIZE, SIZE, batch_first=True)
        self.guess = nn.ModuleList(nn.Sequential(nn.Linear(SIZE, 256), nn.GELU(), nn.Linear(256, dim)) for _ in (0, *AHEAD))

    def latent(self, x, who):
        return self.recurrent(self.project(x))[0], None

    def loss(self, b):
        h, x, real = self.latent(b["x"], None)[0], b["x"], b["real"]
        out = 0
        for k, g in zip((0, *AHEAD), self.guess):
            out = out + (g(h[:, :x.shape[1] - k]) - x[:, k:]).pow(2).mean(-1)[real[:, k:]].mean()
        return out


class Actions(nn.Module):
    """A code says what changed between two moments 3 samples apart, just enough to get from one to the other. The vector is a GRU
    over the codes so far, trained to guess the next code."""
    STEP, CODES, TOKENS = 3, 16, 4

    def __init__(self, dim):
        super().__init__()
        self.change = nn.Sequential(nn.Linear(2 * dim, 256), nn.GELU(), nn.Linear(256, self.TOKENS * 16))
        self.book = nn.Parameter(torch.randn(self.TOKENS, self.CODES, 16))
        self.go = nn.Sequential(nn.Linear(dim + self.TOKENS * 16, 512), nn.GELU(), nn.Linear(512, dim))
        self.recurrent = nn.GRU(self.TOKENS * 16, SIZE, batch_first=True)
        self.next = nn.Linear(SIZE, self.TOKENS * self.CODES)

    def codes(self, x):
        before = torch.cat([x[:, :1].expand(-1, self.STEP, -1), x[:, :-self.STEP]], 1)
        e = self.change(torch.cat([before, x], -1)).unflatten(-1, (self.TOKENS, 16))
        far = (e[..., None, :] - self.book).pow(2).sum(-1)
        which = far.argmin(-1)
        q = torch.stack([self.book[i][which[..., i]] for i in range(self.TOKENS)], -2)
        return before, e, q, which

    def latent(self, x, who):
        _, e, q, _ = self.codes(x)
        return self.recurrent((e + (q - e).detach()).flatten(-2).detach())[0], None

    def loss(self, b):
        x, real = b["x"], b["real"]
        before, e, q, which = self.codes(x)
        thru = (e + (q - e).detach()).flatten(-2)
        out = (self.go(torch.cat([before, thru], -1)) - (x - before)).pow(2).mean(-1)[real].mean() * 4
        out = out + (q - e.detach()).pow(2).mean((-1, -2))[real].mean() + 0.25 * (e - q.detach()).pow(2).mean((-1, -2))[real].mean()
        if self.training:  # codes nobody uses move to where the data is
            used = F.one_hot(which[real], self.CODES).sum(0)                # [tokens, codes]
            some = e[real].detach()
            for i, c in (used == 0).nonzero().tolist():
                if np.random.random() < 0.05:
                    self.book.data[i, c] = some[np.random.randint(len(some)), i]
        h = self.recurrent(thru.detach())[0]
        guess = self.next(h[:, :-self.STEP]).unflatten(-1, (self.TOKENS, self.CODES))
        want = which[:, self.STEP:].masked_fill(~real[:, self.STEP:, None], -100)
        return out + 0.25 * F.cross_entropy(guess.flatten(0, 2), want.flatten())


class Prototypes(nn.Module):
    """A look at the last 8 samples is placed among 32 prototypes that all robots share. Two disturbed copies must agree on the
    prototype, all prototypes must be used, and moments close in time must be close."""
    WINDOW = 8

    def __init__(self, dim):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.3), nn.Linear(dim, SIZE), nn.GELU())
        self.time = nn.Sequential(nn.Conv1d(SIZE, SIZE, 4), nn.GELU(), nn.Conv1d(SIZE, SIZE, 5))
        self.types = nn.Linear(SIZE, 32, bias=False)

    def latent(self, x, who):
        z = self.project(x).transpose(1, 2)
        return F.normalize(self.time(F.pad(z, (self.WINDOW - 1, 0), mode="replicate")).transpose(1, 2), dim=-1), None

    def loss(self, b):
        real, sides = b["real"], []
        for _ in range(2):
            x = b["x"] + 0.1 * torch.randn_like(b["x"]) if self.training else b["x"]
            sides.append(self.latent(x, None)[0])
        pick = real.nonzero()[torch.randperm(int(real.sum()), device=real.device)[:1024]]
        a, c = (s[pick[:, 0], pick[:, 1]] for s in sides)
        w = F.normalize(self.types.weight, dim=-1)
        la, lc = a @ w.T, c @ w.T
        with torch.no_grad():
            qa, qc = (self.share(v) for v in (la, lc))
        out = -((qa * F.log_softmax(lc / 0.1, -1)).sum(-1) + (qc * F.log_softmax(la / 0.1, -1)).sum(-1)).mean() / 2
        near = (pick[:, 1] + torch.randint(1, 4, (len(pick),), device=pick.device)).clamp(max=real.shape[1] - 1)
        ok = real[pick[:, 0], near]
        d = sides[1][pick[:, 0], near]
        return out + 0.5 * F.cross_entropy((a @ d.T / 0.1)[ok], torch.arange(len(a), device=a.device)[ok])

    @staticmethod
    def share(scores):
        q = (scores / 0.05).exp().T
        q = q / q.sum()
        for _ in range(3):
            q = q / q.sum(1, keepdim=True) / q.shape[0]
            q = q / q.sum(0, keepdim=True) / q.shape[1]
        return (q * q.shape[1]).T


def make(kind, dim, answers, robots):
    net = Told(kind, dim, answers, robots) if kind in TOLD else dict(world=World, actions=Actions, prototypes=Prototypes)[kind](dim)
    if dim < 100:  # a handful of positions: dropping some would hide the scene, and a LayerNorm would mix them up
        for part in net.modules():
            for name, child in list(part.named_children()):
                if isinstance(child, nn.Dropout) or (isinstance(child, nn.LayerNorm) and child.normalized_shape == (dim,)):
                    setattr(part, name, nn.Identity())
    return net


def fit(net, train, valid, seed, device, steps=1500, lr=1e-3, params=None):
    opt = torch.optim.AdamW(params or net.parameters(), lr, weight_decay=0.05)
    rng, best, kept, at = np.random.default_rng(seed), np.inf, None, 0
    t, v = batch(train, device), [(len(valid[i:i + 16]) / len(valid), batch(valid[i:i + 16], device)) for i in range(0, len(valid or ()), 16)]
    by = {}
    for i, e in enumerate(train):
        by.setdefault(e["seed"], []).append(i)
    if getattr(net, "variant", "") == "stems" and params is None:
        net.known.data[t["who"].unique()] = 1
    several, cuts = [s for s in by if len(by[s]) > 1], train[0].get("cuts", [0, 1])
    for step in range(1, steps + 1):
        if len(train) <= 16:
            pick = np.arange(len(train))
        elif getattr(net, "variant", "") == "aligned":  # the same tasks on two or more robots
            pick = np.concatenate([rng.permutation(by[s])[:4] for s in rng.choice(several, 5, replace=False)])[:16]
        else:
            pick = rng.choice(len(train), 16, replace=False)
        i = torch.as_tensor(pick, device=device)
        size = int(t["real"][i].sum(1).max())
        b = {k: a[i] if a.dim() == 1 else a[i, :size] for k, a in t.items()}
        if getattr(net, "variant", "") == "hiding" and len(cuts) > 2:
            for n in np.flatnonzero(rng.random(len(i)) < 0.5):
                part = rng.integers(len(cuts) - 1)
                b["x"][n, :, cuts[part]:cuts[part + 1]] = 0
        loss = net.loss(b)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if v and (step % 100 == 0 or step == steps):
            net.eval()
            with torch.no_grad():
                torch.manual_seed(0)
                now = sum(share * float(net.loss(b)) for share, b in v)
            net.train()
            if now < best:
                best, kept, at = now, {k: a.clone() for k, a in net.state_dict().items()}, step
    if v:
        net.load_state_dict(kept)
    return net.eval(), at


def vectors(net, eps, device):
    with torch.no_grad():
        for i in range(0, len(eps), 16):
            b = batch(eps[i:i + 16], device)
            for e, h in zip(eps[i:i + 16], net.latent(b["x"], b["who"])[0].float().cpu().numpy()):
                e["h"] = h[:len(e["x"])]


# ---- judging ----
def readers(a, ys, masks, device, weight=None, l2=1e-2):
    """For each question one linear layer from vectors to answers, all fitted at once and to the end. masks: which rows count."""
    mean, sd = a.mean(0), a.std(0) + 1e-4
    scale = lambda v: torch.tensor((v - mean) / sd / a.shape[1] ** 0.5, dtype=torch.float32, device=device)  # noqa: E731
    x, sizes = scale(a), [int(y.max()) + 1 for y in ys]
    y = [torch.tensor(np.where(m, v, -100), device=device) for v, m in zip(ys, masks)]
    each = torch.tensor(np.ones(len(a)) if weight is None else weight, dtype=torch.float32, device=device)
    total = [(each * (v >= 0)).sum() for v in y]
    w = torch.zeros(a.shape[1] + 1, sum(sizes), device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        out = (x @ w[:-1] + w[-1]).split(sizes, 1)
        loss = sum((F.cross_entropy(o, v, reduction="none", ignore_index=-100) * each).sum() / t for o, v, t in zip(out, y, total)) + l2 / a.shape[1] * (w[:-1] ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w = w.detach()
    return lambda v: [o.argmax(1).cpu().numpy() for o in (scale(v) @ w[:-1] + w[-1]).split(sizes, 1)]


def judge(train, test, device, key="h", extra=()):
    """Scores, and each test episode's own (for intervals over tasks). extra: episodes of a new robot that count for half."""
    fitted, out, each = [*train, *extra], {}, [dict(robot=e["robot"], seed=e["seed"]) for e in test]
    a, y, held = (np.concatenate([e[k][::2] for e in fitted]) for k in (key, "y", "held"))
    weight = None
    if extra:
        n, m = (sum(len(e["y"][::2]) for e in part) for part in (train, extra))
        weight = np.concatenate([np.full(n, 1 / n), np.full(m, 1 / m)])
    read = readers(a, y.T, [held] * 4 + [np.ones(len(a), bool)], device, weight)
    said = read(np.concatenate([e[key] for e in test]))
    cuts = np.cumsum([len(e["y"]) for e in test])[:-1]
    for i, q in enumerate((*QUESTIONS, "skill")):
        name, parts = NAMES.get(q, q), np.split(said[i], cuts)
        for r, s, e in zip(each, parts, test):
            hit = s == e["y"][:, i]
            if q == "skill":
                r[name] = float(hit.mean())
            elif e["held"].any():
                r[name] = float(hit[e["held"]].mean())
        if q == "skill":
            b = np.concatenate([e["y"][:, i] for e in test])
            out[name] = float(np.mean([(said[i][b == k] == k).mean() for k in np.unique(b)]))
        else:
            out[name] = float(np.mean([r[name] for r in each if name in r]))
    return out, each


def usual(train, test):
    out = {}
    for i, q in enumerate(QUESTIONS):
        top = np.bincount(np.concatenate([e["y"][e["held"], i] for e in train])).argmax()
        out[NAMES[q]] = float(np.mean([(e["y"][e["held"], i] == top).mean() for e in test if e["held"].any()]))
    out["skill"] = 1 / len(np.unique(np.concatenate([e["y"][:, 4] for e in test])))
    return out


def bodies(train, test, device):
    """robot, across: see the top."""
    some = lambda eps: (np.concatenate([e["h"][::3] for e in eps]), np.concatenate([np.full(len(e["h"][::3]), e["who"]) for e in eps]))  # noqa: E731
    (a, b), (c, d) = some(train), some(test)
    robot = float((readers(a, [b], [np.ones(len(a), bool)], device)(c)[0] == d).mean())
    v = F.normalize(torch.tensor(c, device=device) - torch.tensor(a.mean(0), device=device), dim=-1)
    skill, seed = (torch.tensor(np.concatenate([k(e) for e in test]), device=device) for k in (lambda e: e["y"][::3, 4], lambda e: np.full(len(e["h"][::3]), e["seed"])))
    who = torch.tensor(d, device=device)
    near = (v @ v.T).masked_fill((who[:, None] == who[None]) | (seed[:, None] == seed[None]), -9).argmax(1)
    hit = skill[near] == skill
    return dict(robot=robot, across=float(np.mean([hit[skill == k].float().mean().item() for k in skill.unique()])))


def run(eps, names, kind, args, device):
    t0, split = time.time(), {k: [e for e in eps if split_of(e["seed"]) == k and e["seed"] < LONG] for k in ("train", "valid", "test")}
    new = lambda e: e["robot"] == args.without  # noqa: E731
    train, valid = ([e for e in split[k] if not new(e)] for k in ("train", "valid"))
    test = [e for e in split["test"] if args.without is None or new(e)]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dim = eps[0]["x"].shape[1]
    row = dict(eyes=args.eyes, kind=kind, without=args.without, seed=args.seed, trained_on=len(train), tested_on=len(test))
    if kind == "eyes":  # the encoder's vector itself
        for e in eps:
            e["h"] = e["x"]
        net = None
    else:
        net = make(kind, dim, [*(len(names[q]) for q in QUESTIONS), len(names["skill"])], len(names["robot"])).to(device)
        net, row["step"] = fit(net, train, valid, args.seed, device, args.steps)
        row["weights"] = sum(p.numel() for p in net.parameters())
        vectors(net, eps, device)
    row["scores"], row["each"] = judge(train, test, device)
    row["usual"] = usual(train, test)
    longer = [e for e in eps if e["seed"] >= LONG and (args.without is None or new(e))]
    if longer:  # tasks with other skills in between, never trained on
        row["long"], row["long_each"] = judge(train, longer, device)
        row["long_usual"] = usual(train, longer)
    if args.without is None:
        row["scores"] |= bodies(train, test, device)
        if args.save and net is not None:
            for e in eps:
                np.save(e["folder"] / f"latent_mem-{kind}.npy", e["h"].astype(np.float32))
            torch.save(dict(net=net.state_dict(), dim=dim, names=names), Path(args.folder) / f"variant_{args.eyes}_{kind}.pt")
    else:
        few = [e for e in split["train"] if new(e)][:args.few]
        row["few"] = len(few)
        if kind == "stems":  # the new robot's own input layer starts as the average of the others and learns from its few episodes
            me, known = few[0]["who"], net.known.nonzero()[:, 0].tolist()
            for p, *others in zip(net.stems[me].parameters(), *(net.stems[k].parameters() for k in known)):
                p.data = torch.stack([o.data for o in others]).mean(0)
            net.known.data[me] = 1
            fit(net.train(), few, None, args.seed, device, 200, 3e-4, list(net.stems[me].parameters()))
            vectors(net, eps, device)
        row["few_scores"], row["few_each"] = judge(train, test, device, extra=few)
    row["seconds"] = round(time.time() - t0)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--eyes", default="dinosiglip@shared")
    p.add_argument("--kinds", nargs="+", default=["all"], help="names from KINDS, eyes for the encoder's vector itself, or all")
    p.add_argument("--without", nargs="*", default=[None], help="robots to leave out of training, one run each. all: each in turn")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--few", type=int, default=6)
    p.add_argument("--robots", nargs="*", help="only these robots")
    p.add_argument("--memory", type=float, default=3, help="GB of the graphics card it may take")
    p.add_argument("--below", type=int, default=10 ** 9, help="only episodes with a smaller seed. Below 50, all robots did the same tasks")
    p.add_argument("--save", action="store_true", help="write each hidden vector next to its episode, for the page")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":  # the card is shared: rather fail here than take memory from others
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory * 1e9 / torch.cuda.get_device_properties(0).total_memory))
    out = args.out or args.folder / "variants.jsonl"
    done = {tuple(json.loads(line)[k] for k in ("eyes", "kind", "without", "seed")) for line in out.read_text().splitlines()} if out.exists() else set()
    kinds, everyone = ["eyes", *KINDS] if args.kinds == ["all"] else args.kinds, args.without
    if everyone == ["all"]:
        everyone = sorted({json.loads(f.read_text())["robot"] for f in args.folder.glob("*/*/facts.json")})
    for args.without in everyone:
        todo = [k for k in kinds if (args.eyes, k, args.without, args.seed) not in done]
        if not todo:
            continue
        eps, names = load(args.folder, args.eyes, args.robots, pick=lambda s: s < args.below)
        reduce(eps, [e for e in eps if split_of(e["seed"]) == "train" and e["seed"] < LONG and e["robot"] != args.without])
        for kind in todo:
            row = run(eps, names, kind, args, device)
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(args.eyes, kind, f"without {args.without}" if args.without else "", {k: round(v, 2) for k, v in row["scores"].items()},
                  {k: round(v, 2) for k, v in row.get("few_scores", {}).items()}, f"{row['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
