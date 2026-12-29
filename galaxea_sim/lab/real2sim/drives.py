"""How the real arm follows its commands, fitted to the recordings (SIMPLER, arXiv 2405.05941, fits its drives the same way).

    q[t+1] = q[t] + a (u[t-d] + c + s u[t-d] - q[t])      per joint: lag a, delay d, sag c + s u

python -m galaxea_sim.lab.real2sim.drives <yam.npz> <out.json>     fits demos 0-6 and checks on 7-9"""
import json
import sys

import numpy as np
from scipy.optimize import least_squares

JOINTS = [0, 1, 2, 3, 4, 5]


def run(p, d, u, q0):
    a, c, s = p
    out, q = np.empty(len(u)), q0
    for t in range(len(u)):
        out[t] = q
        x = u[max(0, t - d)]
        q = q + a * (x * (1 + s) + c - q)
    return out


def fit(data, train=range(7), check=range(7, 10)):
    eps = [np.where(data["ep"] == e)[0] for e in range(10)]
    rows = []
    for j in JOINTS:
        best = None
        for d in range(0, 6):
            r = lambda p: np.concatenate([run(p, d, data["action"][eps[e], j], data["state"][eps[e][0], j]) - data["state"][eps[e], j] for e in train])  # noqa: E731,B023
            o = least_squares(r, [0.5, 0.0, 0.0], bounds=([0.02, -0.2, -0.3], [1.0, 0.2, 0.3]), max_nfev=12, diff_step=1e-3)
            if best is None or o.cost < best[0]:
                best = (o.cost, d, o.x, np.sqrt(np.mean(o.fun ** 2)))
        _, d, p, e_fit = best
        errs = lambda f: float(np.sqrt(np.mean(np.concatenate([f(eps[e]) - data["state"][eps[e], j] for e in check]) ** 2)))  # noqa: E731
        rows.append(dict(joint=j + 1, delay=d, lag=float(p[0]), sag=float(p[1]), sag_per_rad=float(p[2]), fit=float(e_fit),
                         check=errs(lambda i: run(p, d, data["action"][i, j], data["state"][i[0], j])),
                         check_before=errs(lambda i: data["action"][i, j])))
        print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    data = dict(np.load(sys.argv[1]))
    json.dump(fit(data), open(sys.argv[2], "w"), indent=1)
