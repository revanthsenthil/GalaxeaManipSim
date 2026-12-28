"""How the success of single skills adds up over a long task, and whether that matches what was measured.

A skill i works with probability p_i when its start condition holds. A unit (a put, tap or push) is a chain of skills, tried
again as a whole when one fails: one try works with q = p_1 p_2 ... p_n, and K tries with Q = 1 - (1 - q)^K, if tries are
independent. A task of units needs all of them: P = Q_1 Q_2 ... Q_m. See xmem/SKILLS.md.
"""
import json
from collections import Counter, defaultdict
from math import prod
from pathlib import Path

from .rollout import wilson


def chain(ps):
    """Success of skills one after the other, with no second try."""
    return prod(ps)


def with_tries(q, tries):
    """Success of a unit that is tried up to `tries` times, if each try is independent."""
    return 1 - (1 - q) ** tries


def mean_tries(q, tries):
    """Tries used on average."""
    return sum((1 - q) ** k for k in range(tries))


def impossible_share(q, all_tries, tries):
    """Units that no try can do (b), and how often a try works on the others (r), from the rates of one try and of all tries:
    q = (1 - b) r and Q = (1 - b) (1 - (1 - r)^K)."""
    if q <= 0 or all_tries <= q:
        return 1 - all_tries, 1.0
    lo, hi = 1e-6, 1.0
    for _ in range(60):  # Q / q falls from K to 1 as r goes from 0 to 1
        r = (lo + hi) / 2
        lo, hi = (r, hi) if with_tries(r, tries) / r > all_tries / q else (lo, r)
    return max(0.0, 1 - q / r), r


def _rate(outcomes):
    k, n = sum(outcomes), len(outcomes)
    lo, hi = wilson(k, n)
    return dict(worked=k, of=n, rate=round(k / n, 4), interval_95=[round(lo, 4), round(hi, 4)])


def measure(runs, tries=4):
    """From the results of finished runs: every skill's rate, the units' rates in one try and in several, and for the whole
    tasks the measured rate next to the one the model gives. Episodes that ended in an error are listed, not hidden."""
    skills, ones, units, tasks, errors, plans, cells = defaultdict(list), [], [], [], [], [], defaultdict(list)
    for path in sorted(p for run in runs for p in Path(run).rglob("result.json")):
        row = json.loads(path.read_text())
        if row.get("error"):
            errors.append(str(path))
            continue
        tasks.append(bool(row["success"]))
        done = [e for e in row["log"] if "unit" in e]
        for e in row["log"]:
            if "skill" in e:
                skills[e["skill"]].append(bool(e["met"]))
        ones += [e["met"] and e["tries"] == 1 for e in done]
        units += [bool(e["met"]) for e in done]
        if row["success"]:
            plans.append(len(done))
        config = path.parents[1] / "config.json"
        if config.exists():
            scene = json.loads(config.read_text())["scene"]
            cells[scene["robot"], scene["name"]].append((bool(row["success"]), [(e["unit"], bool(e["met"])) for e in done]))
    if not tasks:
        raise ValueError("no finished episodes there")
    out = dict(episodes=len(tasks), errors=errors, skills={k: _rate(v) for k, v in sorted(skills.items())}, tasks=_rate(tasks))
    if units:
        q, length = sum(ones) / len(ones), sum(plans) / len(plans) if plans else None
        out.update(unit_one_try=_rate(ones), unit_all_tries=dict(_rate(units), if_tries_were_independent=round(with_tries(q, tries), 4)))
        b, r = impossible_share(q, sum(units) / len(units), tries)
        out["retries"] = dict(impossible_share=round(b, 4), one_try_on_the_rest=round(r, 4))
        if length:
            out["task_model"] = dict(units_per_task=round(length, 2), without_retries=round(q ** length, 4),
                                     independent_tries=round(with_tries(q, tries) ** length, 4), measured_units=round((sum(units) / len(units)) ** length, 4))
    if len(cells) > 1:
        out["from_other_tasks"] = compose(cells)
    return out


def compose(cells):
    """Every task's success as the math gives it from unit rates of the same robot's other tasks, next to the measured one.
    cells: (robot, task) -> [(success, [(unit, worked)])]. Rates get one success and one failure added at the pooled rate, so
    that a few episodes don't make a rate of exactly 0 or 1."""
    pooled = defaultdict(list)
    for eps in cells.values():
        for _, units in eps:
            for name, met in units:
                pooled[name].append(met)
    rows = []
    for (robot, task), eps in sorted(cells.items()):
        plans = [Counter(name for name, _ in units) for ok, units in eps if ok] or [Counter(name for name, _ in max((u for _, u in eps), key=len))]
        plan = plans[0]
        other = defaultdict(list)
        for (r2, t2), more in cells.items():
            if r2 == robot and t2 != task:
                for _, units in more:
                    for name, met in units:
                        other[name].append(met)
        rate = {name: (sum(other[name]) + 2 * sum(pooled[name]) / len(pooled[name])) / (len(other[name]) + 2) for name in plan}
        rows.append(dict(robot=robot, task=task, units=dict(plan), predicted=round(prod(rate[k] ** n for k, n in plan.items()), 3),
                         worked=sum(ok for ok, _ in eps), of=len(eps)))
    return rows
