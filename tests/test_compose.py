"""Random long tasks, and the kinds of math that predict their success. No simulator needed, so these are quick."""
import numpy as np
import pytest

from galaxea_sim.lab import compose_fit as fit
from galaxea_sim.lab.chains import CUBES, SCENE, SINGLES, chain, single


def test_same_seed_same_chain():
    assert chain(7) == chain(7) and chain(7)["steps"] != chain(8)["steps"]
    assert {len(chain(s)["steps"]) for s in range(20)} == {2, 3, 4, 5, 6}


@pytest.mark.parametrize("seed", range(60))
def test_chains_are_possible(seed):
    """Nothing is touched while something stands on it, and only one cube is on the mat."""
    on = {}
    for step in chain(seed)["steps"]:
        (name, args), = step.items()
        objs = args if name in ("put", "swap") else [args[0] if isinstance(args, list) else args]
        assert not any(o in on.values() for o in objs), (seed, step, on)
        if name == "put":
            on[args[0]] = args[1]
        elif name == "put_back":
            on.pop(args, None)
        elif name in ("swap", "reorient", "put_aside", "nudge"):
            assert not any(o in on for o in objs if o in CUBES)


def test_tracked_state():
    plan = [{"put": ["blue cube", "red mat"]}, {"put": ["red cube", "blue cube"]}, {"put_back": "red cube"}]
    s = fit.track(plan)
    assert s[1][2] == 1 and s[2][0] == 1 and s[2][2] == 0  # goes on top of a cube, is taken from there, ends on the table
    assert abs(s[2][3] - 0.22) < 1e-9                       # back at the side it came from
    assert fit.kinds(plan) == ["put_mat", "put_cube", "put_spot"]
    assert [o["id"] for o in SCENE] == ["red_mat", "red_cube", "blue_cube", "green_cube"]


def test_pooling_pulls_small_samples():
    rate = fit.pooled({"a": (3, 3), "b": (0, 3), "c": (90, 100), "d": (85, 100), "e": (95, 100)})
    assert rate["a"] < 1 and rate["b"] > 0
    assert abs(rate["c"] - 0.9) < 0.04


def test_tries_differ():
    """Half of the situations are hopeless and half always work: after a failure, the next try must look bad."""
    a, b = fit.tries_differ([(1, True)] * 100 + [(4, False)] * 100)
    assert a / (a + b + 1) < 0.35 * a / (a + b)
    a, b = fit.tries_differ([(1, True)] * 128 + [(2, True)] * 64 + [(3, True)] * 32 + [(4, True)] * 16 + [(4, False)] * 16)  # a fair coin each time
    assert a / (a + b + 1) > 0.85 * a / (a + b)


def fake(rng, robot, task, plan, rate):
    kinds, met = fit.kinds(plan), []
    for i, k in enumerate(kinds):
        met.append(bool(rng.random() < rate(kinds, i)))
        if not met[-1]:
            break
    return dict(robot=robot, task=task, seed=0, plan=plan, kinds=kinds, state=fit.track(plan), met=met, success=all(met) and len(met) == len(kinds),
                log=[dict(unit=k, tries=1 if m else 4, met=m) for k, m in zip(kinds, met)])


def test_conditional_math_wins_where_the_order_matters():
    """If a step mostly fails right after a swap, only the math that looks at the step before can know it."""
    rng = np.random.default_rng(0)

    def rate(kinds, i):
        return 0.2 if i and kinds[i - 1] == "swap" else 0.97
    singles = [fake(rng, r, f"one_{k}_{s}", single(k, s)["steps"], rate) for k in SINGLES for s in range(12) for r in "xy"]
    train = [fake(rng, r, f"t{s}", chain(100 + s)["steps"], rate) for s in range(80) for r in "xy"]
    test = [fake(rng, r, f"c{s}", chain(s)["steps"], rate) for s in range(80) for r in "xy"]
    out = fit.judge(fit.fit_all(singles, train), test, draws=300)
    assert out["models"]["P3"]["brier"] < out["models"]["P0m"]["brier"] - 0.02
    hit = [i for i, r in enumerate(test) if "swap" in r["kinds"][:-1]]  # the chains in which something follows a swap
    said, better = (np.mean([out["rows"][i][k] for i in hit]) for k in ("P0m", "P3"))
    happened = np.mean([out["rows"][i]["worked"] for i in hit])
    assert said > happened + 0.3 and abs(better - happened) < 0.15  # the plain product is too hopeful there
