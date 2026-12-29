"""How well can the success of a long task be known beforehand? Several kinds of math, all fitted on the same earlier runs and
judged on long tasks that none of them has seen.

    P0  product          every skill's rate on its own, with tries taken as independent: prod 1 - (1 - q)^K
    P0m product, measured  the same product, with the rate after all tries measured instead of computed
    P1  pooled           P0m with rates of rare skills pulled towards the other robots' (Carpenter; beta-binomial)
    P2  tries differ     some situations are harder, so a second try works less often: 1 - B(a, b+K) / B(a, b) (Weinberg & Gladen 1986)
    P1c in chains        rates of robot and skill, fitted to steps inside chains too. P3 and P4 see the same runs, so what they
                         gain over this one is due to the math and not to more data
    P3  previous skill   the rate given the skill before it: a chain, not a product of parts
    P4  tracked state    the rate given where things are after the steps so far (skill effects as in Konidaris et al. 2018)
    base                 one rate for every step, whatever it is

python -m galaxea_sim.lab.compose_fit --singles A --train B --test C --out FILE"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import betaln, expit

from .chains import SCENE

TRIES = 4
PLACES = {o["id"].replace("_", " "): np.array([o["x"], o["y"]]) for o in SCENE}


# ---- what the plan alone tells: every step's kind, and where things should be by then ----
def kinds(plan):
    out = []
    for step in plan:
        (name, args), = step.items()
        out.append(("put_mat" if args[1] == "red mat" else "put_cube" if isinstance(args[1], str) else "put_spot") if name == "put" else "put_spot" if name == "put_back" else name)
    return out


def track(plan):
    """For every step: height and side of what is picked, the same for where it goes, whether that is on the other side, how
    near the closest other cube is, how high the tower is, and how many steps came before."""
    at, level, first = {k: v.copy() for k, v in PLACES.items()}, {k: 0 for k in PLACES}, {k: v.copy() for k, v in PLACES.items()}
    rows = []
    for i, step in enumerate(plan):
        (name, args), = step.items()
        obj = args[0] if isinstance(args, list) else args
        goal, up = at[obj], level[obj]
        if name == "put":
            goal, up = (at[args[1]], 0 if args[1] == "red mat" else level[args[1]] + 1) if isinstance(args[1], str) else (np.array(args[1]), 0)
        elif name == "put_back":
            goal, up = first[obj], 0
        elif name == "swap":
            goal = at[args[1]]
        elif name == "nudge":
            goal = at[obj] + args[1]
        elif name == "put_aside":
            goal = at[obj] + [0.0, 0.1 if at[obj][1] < 0 else -0.1]
        near = min(np.linalg.norm(at[obj] - at[o]) for o in at if o not in (obj, "red mat"))
        rows.append([level[obj], abs(at[obj][1]), up, abs(goal[1]), float(at[obj][1] * goal[1] < -0.01), min(near, 0.3), at[obj][0], goal[0], i])
        if name == "swap":
            at[obj], at[args[1]] = at[args[1]].copy(), at[obj].copy()
        else:
            at[obj], level[obj] = np.array(goal, float).copy(), up
    return np.array(rows, float)


# ---- what happened ----
def load(folder, arm="lookahead", bump=False):
    rows = []
    for f in sorted(Path(folder).glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("error") or r["arm"] != arm or r["bump"] != bump:
            continue
        r["kinds"], r["state"] = kinds(r["plan"]), track(r["plan"])
        done, n = r["steps_done"], len(r["plan"])
        r["met"] = [True] * n if r["success"] else [True] * min(done, n - 1) + [False]  # the steps that were tried
        rows.append(r)
    return rows


def step_table(rows):
    return [dict(robot=r["robot"], kind=k, prev=r["kinds"][i - 1] if i else "start", state=r["state"][i], met=m, group=f"{r['robot']}/{r['task']}/{r['seed']}")
            for r in rows for i, (k, m) in enumerate(zip(r["kinds"], r["met"]))]


def tries_table(rows):
    """(robot, kind, tries used, worked) of the first unit of every single-step run."""
    out = []
    for r in rows:
        units = [e for e in r["log"] if "unit" in e]
        out += [(r["robot"], r["kinds"][0], e["tries"], e["met"]) for e in units]
    return out


# ---- the kinds of math ----
def pooled(cells):
    """(k, n) per cell -> rate per cell, pulled towards the mean by a strength that is fitted to how much the cells differ."""
    k, n = (np.array([c[i] for c in cells.values()], float) for i in (0, 1))
    mean = (k.sum() + 1) / (n.sum() + 2)
    o = minimize_scalar(lambda s: -np.sum(betaln(k + mean * np.exp(s), n - k + (1 - mean) * np.exp(s)) - betaln(mean * np.exp(s), (1 - mean) * np.exp(s))), bounds=(-2, 6), method="bounded")
    s = np.exp(o.x)
    return {c: (a + mean * s) / (b + s) for c, a, b in zip(cells, k, n)}


def tries_differ(used):
    """a, b of the spread of difficulty, from (tries, worked) pairs."""
    def cost(v):
        a, b = np.exp(v)
        return -sum(betaln(a + 1, b + t - 1) - betaln(a, b) if ok else betaln(a, b + t) - betaln(a, b) for t, ok in used) + 0.02 * np.sum(v ** 2)
    return np.exp(minimize(cost, [1.0, 0.0], method="Nelder-Mead").x)


class Logit:
    """Logistic regression with a ridge. The ridge's strength is chosen by leaving out whole runs."""
    def __init__(self, columns):
        self.columns = columns

    def x(self, t):
        return np.array([[c(r) for c in self.columns] for r in t], float)

    def _fit(self, X, y, lam):
        def cost(w):
            z = X @ w[1:] + w[0]
            return np.sum(np.logaddexp(0, z) - y * z) + lam * np.sum(w[1:] ** 2) / 2, np.r_[np.sum(expit(z) - y), X.T @ (expit(z) - y) + lam * w[1:]]
        return minimize(cost, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B").x

    def fit(self, t):
        X, y = self.x(t), np.array([r["met"] for r in t], float)
        self.mean, self.std = X.mean(0), X.std(0) + 1e-6
        X = (X - self.mean) / np.maximum(self.std, 0.2)
        names = sorted({r["group"] for r in t})
        fold = np.array([names.index(r["group"]) % 5 for r in t])
        best = min((sum(self._loss(X[fold == f], y[fold == f], self._fit(X[fold != f], y[fold != f], lam)) for f in range(5)), lam) for lam in (1, 3, 10, 30, 100))
        self.lam, self.w = best[1], self._fit(X, y, best[1])
        return self

    @staticmethod
    def _loss(X, y, w):
        z = X @ w[1:] + w[0]
        return float(np.sum(np.logaddexp(0, z) - y * z))

    def __call__(self, t):
        return expit((self.x(t) - self.mean) / np.maximum(self.std, 0.2) @ self.w[1:] + self.w[0])


def is_(key, value):
    return lambda r: float(r[key] == value)


def both(robot, kind):
    return lambda r: float(r["robot"] == robot and r["kind"] == kind)


def fit_all(singles, train):
    """name -> function(rows of a plan) -> the chance of every step."""
    one, many = step_table(singles), step_table(singles + train)
    robots, ks = sorted({r["robot"] for r in many}), sorted({r["kind"] for r in many})
    cells, first = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for r in one:
        cells[r["robot"], r["kind"]][0] += r["met"]
        cells[r["robot"], r["kind"]][1] += 1
    used = defaultdict(list)
    for robot, kind, t, ok in tries_table(singles):
        first[robot, kind][0] += ok and t == 1
        first[robot, kind][1] += 1
        used[kind].append((t, ok))
    share, rate_all = pooled(cells), np.mean([r["met"] for r in many])
    q1, spread = pooled(first), {}
    everyone = tries_differ([u for v in used.values() for u in v])
    for kind, v in used.items():
        spread[kind] = tries_differ(v) if len(v) > 20 and not all(t == 1 and ok for t, ok in v) else everyone
    n_units = {k: 2 if k == "swap" else 1 for k in ks}  # a swap is a park and two puts, each with its own tries: use the measured count
    for k in ks:
        runs = [sum("unit" in e for e in r["log"]) for r in singles if r["kinds"][0] == k and r["success"]]
        n_units[k] = float(np.mean(runs)) if runs else 1.0
    raw = lambda c, k: c[k][0] / c[k][1] if c[k][1] else rate_all  # noqa: E731

    def p2(r):
        a, b = spread.get(r["kind"], everyone)
        q = q1.get((r["robot"], r["kind"]), a / (a + b))
        s = a + b  # the same spread around this robot's own first-try rate
        a, b = np.clip(q, 1e-3, 1 - 1e-3) * s, (1 - np.clip(q, 1e-3, 1 - 1e-3)) * s
        return (1 - np.exp(betaln(a, b + TRIES) - betaln(a, b))) ** n_units.get(r["kind"], 1)
    main = [*[is_("robot", x) for x in robots], *[is_("kind", x) for x in ks], *[both(a, b) for a in robots for b in ks]]
    prev = [is_("prev", x) for x in ["start", *ks]]
    state = [(lambda r, j=j: r["state"][j]) for j in range(9)]
    p1c, p3, p4 = Logit(main).fit(many), Logit(main + prev).fit(many), Logit(main + state).fit(many)
    return {
        "base": lambda t: np.full(len(t), rate_all),
        "P0": lambda t: np.array([(1 - (1 - raw(first, (r["robot"], r["kind"]))) ** TRIES) ** n_units.get(r["kind"], 1) for r in t]),
        "P0m": lambda t: np.array([raw(cells, (r["robot"], r["kind"])) for r in t]),
        "P1": lambda t: np.array([share.get((r["robot"], r["kind"]), rate_all) for r in t]),
        "P2": lambda t: np.array([p2(r) for r in t]),
        "P1c": p1c, "P3": p3, "P4": p4}


# ---- judging ----
def judge(models, test, draws=2000, seed=0):
    y = np.array([r["success"] for r in test], float)
    P = {}
    for name, f in models.items():
        P[name] = np.array([np.prod(f([dict(robot=r["robot"], kind=k, prev=r["kinds"][i - 1] if i else "start", state=r["state"][i]) for i, k in enumerate(r["kinds"])])) for r in test])
    names = sorted({r["task"] for r in test})  # the same task on nine robots is not nine independent tasks
    of, rng = np.array([names.index(r["task"]) for r in test]), np.random.default_rng(seed)
    where = [np.where(of == i)[0] for i in range(len(names))]
    picks = [np.concatenate([where[j] for j in rng.integers(0, len(names), len(names))]) for _ in range(draws)]
    out = {}
    for name, p in P.items():
        c = np.clip(p, 0.02, 0.98)
        sq, ref = (p - y) ** 2, (P["P0"] - y) ** 2
        ll = -(y * np.log(c) + (1 - y) * np.log(1 - c))
        rank = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable")  # noqa: E731
        pos, neg = p[y == 1], p[y == 0]
        out[name] = dict(brier=round(sq.mean(), 4), brier_95=[round(float(v), 4) for v in np.percentile([sq[i].mean() for i in picks], [2.5, 97.5])],
                         better_than_P0=round(float((ref - sq).mean()), 4), better_95=[round(float(v), 4) for v in np.percentile([(ref - sq)[i].mean() for i in picks], [2.5, 97.5])],
                         log_loss=round(float(ll.mean()), 4), said=round(float(p.mean()), 4), happened=round(float(y.mean()), 4),
                         orders_right=round(float((pos[:, None] > neg).mean() + (pos[:, None] == neg).mean() / 2), 4) if len(pos) and len(neg) else None)
        del rank
    lengths = np.array([len(r["plan"]) for r in test])
    by = {int(n): dict(n=int((lengths == n).sum()), happened=round(float(y[lengths == n].mean()), 3), **{k: round(float(p[lengths == n].mean()), 3) for k, p in P.items()}) for n in np.unique(lengths)}
    return dict(models=out, by_length=by, tests=len(test), tasks=len(names), rows=[dict(robot=r["robot"], task=r["task"], length=len(r["plan"]), worked=bool(r["success"]), **{k: round(float(P[k][i]), 3) for k in P}) for i, r in enumerate(test)])


def grasp_model(folder):
    """Two small models for compose.Choosy: does the grasp hold, and can what follows be done, given how it was taken."""
    from transforms3d.quaternions import quat2mat

    from .compose import grasp_features
    single_arm, X, A, B = {"franka", "widowx"}, [], [], []
    for f in sorted(Path(folder).glob("*.json")):
        r = json.loads(f.read_text())
        log = [e for e in r.get("log", []) if "skill" in e]
        for i, e in enumerate(log):
            if e["skill"] != "grasp" or "hand" not in e:
                continue
            after = log[i + 1:i + 6]
            goal = next((a["goal"] for a in after if "goal" in a), None)
            if goal is None and e["met"]:
                continue
            X.append(grasp_features(r["robot"] not in single_arm, e["side"], np.array(e["hand"][:3]), quat2mat(e["hand"][3:]), np.array(goal or e["at"])))
            A.append(e["met"] and bool(after) and (after[0]["skill"] != "lift" or after[0]["met"]))
            B.append(bool(A[-1]) and all(a["met"] for a in after if a["skill"] in ("move_over", "lower", "release", "go_to")))
    X, A, B = np.array(X), np.array(A, float), np.array(B, float)
    mean, std = X.mean(0), X.std(0) + 1e-3
    fit = Logit([])._fit
    Z = (X - mean) / std
    held = A == 1
    return dict(mean=mean.tolist(), std=std.tolist(), weights=[fit(Z, A, 3.0).tolist(), fit(Z[held], B[held], 3.0).tolist()], grasps=len(A), held=float(A.mean()), carried=float(B[held].mean()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--singles", type=Path)
    p.add_argument("--train", type=Path)
    p.add_argument("--test", type=Path)
    p.add_argument("--grasps", type=Path, nargs="*", help="fit the grasp model to these runs instead")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.grasps:
        res = grasp_model(a.grasps[0])
    else:
        res = judge(fit_all(load(a.singles), load(a.train)), load(a.test))
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
