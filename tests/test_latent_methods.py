"""Tests for the ways to look inside (lab/latent/methods.py), on made-up vectors with a known answer: python tests/test_latent_methods.py"""
import sys
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:  # the simulator environment has no torch
    import pytest
    pytest.skip("needs torch", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).parents[1] / "galaxea_sim" / "lab" / "latent"))
import methods as M  # noqa: E402
import variants as V  # noqa: E402
from memory import QUESTIONS  # noqa: E402


def made_up(size=24, noise=0.3, same_code=True):
    """Two robots, 50 tasks. The vectors hold the phase, the robot and the starting place, the last one from the first grasp on."""
    rng, eps = np.random.default_rng(0), []
    codes = {r: rng.normal(size=(5, size)) for r in ("a", "b")}
    if same_code:
        codes["b"] = codes["a"]
    waves, bodies = rng.normal(size=(M.BINS, size)), dict(a=rng.normal(size=size), b=rng.normal(size=size))
    names = dict(zip(QUESTIONS, (list("0123"), list("0123"), ["blue cube", "none yet", "red cube"], ["far left", "far right", "left", "none yet", "right"])), robot=["a", "b"], skill=["x"])
    for seed in range(50):
        final = np.array([rng.integers(4), rng.integers(4), rng.choice([0, 2]), rng.choice([0, 1, 2, 4])])
        for r in ("a", "b"):
            b = np.repeat(np.arange(M.BINS), 3)
            held = b >= M.STARTS[2]
            y = np.where(held[:, None], final, [*final[:2], 1, 3])
            x = waves[b] + bodies[r] + codes[r][y[:, 3]] * held[:, None] + noise * rng.normal(size=(len(b), size))
            eps.append(dict(robot=r, seed=seed, bin=b, held=held, y=np.concatenate([y, np.zeros((len(b), 1), int)], 1), final=final, done=True, v={"mem": x.astype(np.float32)}))
    return M.Study(eps, names, "cpu")


def test_points_of_the_task():
    within = ["repeat/tap"] * 9 + ["put/home", "put/pick/reach", "put/pick/grasp"] + ["put/pick/lift", "put/place/lower"] + ["put/place/retreat", "put_back/put/home", "put_back/put/pick/reach"] + ["put_back/put/place/release", "put_back/put/place/retreat"]
    phase = np.array([M.phase_of(w) for w in within])
    assert phase.tolist() == [0] * 9 + [1] * 3 + [2] * 2 + [3] * 3 + [4, 5]
    b = M.align(phase)
    assert (np.diff(b) >= 0).all() and b[0] == 0 and b[8] == 5 and b[-1] == M.STARTS[5] and b.max() < M.BINS


def test_many_readers_are_the_readers_of_the_table():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, (600, 2))
    a = (np.eye(3)[y[:, 0]] @ rng.normal(size=(3, 10)) + 0.5 * rng.normal(size=(600, 10))).astype(np.float32)
    one = V.readers(a[:400], y[:400].T, [np.ones(400, bool)] * 2, "cpu")(a[400:])
    many = M.read_many(torch.tensor(np.stack([a[:400], a[:400][::-1].copy()])), torch.tensor(np.stack([y[:400].T, y[:400][::-1].T.copy()])), [3, 3])(torch.tensor(np.stack([a[400:]] * 2)))
    for q in range(2):
        for s in range(2):
            assert (many[q][s].argmax(-1).numpy() == one[q]).mean() > 0.98


def test_intervals_draw_tasks_not_moments():
    seeds = np.repeat(np.arange(8), 50)
    v = (seeds % 2).astype(float)                       # every task all right or all wrong: 400 moments, but 8 facts
    mid, low, high = M.over_tasks(v, seeds)
    assert mid == 0.5 and high - low > 0.5
    to = M.swap_tasks(seeds, np.random.default_rng(0))
    assert sorted(to.values()) == list(range(8)) and all(k != t for k, t in to.items())


def test_similarity_measures():
    rng = np.random.default_rng(2)
    a, q = rng.normal(size=(120, 20)), np.linalg.qr(rng.normal(size=(20, 20)))[0]
    assert abs(M.cka(a, 3 * a @ q + 1) - 1) < 1e-6 and abs(M.ranks(a) @ M.ranks(a) - 1) < 1e-9
    assert abs(np.mean([M.cka(rng.normal(size=(40, 60)), rng.normal(size=(40, 60))) for _ in range(20)])) < 0.05   # plain CKA gives about 0.6 here
    assert np.allclose(M.turn(a, 2 * a @ q + 5)(a), 2 * a @ q + 5)


def test_reader_carries_over_only_with_a_shared_code():
    for same in (True, False):
        s = made_up(same_code=same)
        use = s.fit_robots({r: "mem" for r in s.robots}, 3)
        x, y, _ = s.rows("b", s.new, "mem")
        own, far = (use(k, x) == y for k in (1, 0))
        assert own[0, :, 3].mean() > 0.95 and own[1:, :, 3].mean() < 0.5
        assert (far[0, :, 3].mean() > 0.8) == same


def test_random_walk_looks_smooth_too():
    rng = np.random.default_rng(3)
    h = np.cumsum(rng.normal(size=(150, 64)), 0)
    w = M.walk(h, rng)
    assert w.shape == h.shape and np.allclose(sorted(np.linalg.norm(np.diff(w, axis=0), axis=1)), sorted(np.linalg.norm(np.diff(h, axis=0), axis=1)), rtol=1e-3)
    assert M.shares(w, 3).sum() > 0.6                   # 64 independent directions, yet three of them seem to hold most


def test_pacmap_keeps_groups_apart():
    rng = np.random.default_rng(4)
    k = np.repeat(np.arange(3), 60)
    p = M.pacmap((10 * rng.normal(size=(3, 12))[k] + rng.normal(size=(180, 12))).astype(np.float32))
    d = np.linalg.norm(p[:, None] - p[None], axis=-1) + 1e9 * np.eye(180)
    assert (k[d.argsort(1)[:, :5]] == k[:, None]).mean() > 0.98


def test_the_mat_told_the_red_taps_in_the_old_stream():
    """The fault of the recordings made before 2026-12-28. Their tasks must stay reproducible, so the old stream stays."""
    got = M.leak(1000)
    assert got["taps_red"][0] > 0.95 and got["taps_blue"][0] < 0.35


def test_no_shift_tells_an_answer():
    """The scene's nine shifts, alone and in pairs, against every answer of the tasks: right as often as a guess, on seeds not used to fit."""
    from tasks import HOMES, remember, remember_long
    n = 6000
    shift = np.array([np.random.default_rng(s).uniform(-1, 1, 9) for s in range(1, n + 1)])
    cell, half = np.minimum(((shift + 1) * 4).astype(int), 7), np.arange(n) % 2 == 0
    pairs = [(i, j) for i in range(9) for j in range(i, 9)]                                     # i = j: that shift alone

    def best(old, make):
        out = []
        facts = [make(s, "yam", old=old)["facts"] for s in range(1, n + 1)]
        for y in ([f["taps"]["red cube"] for f in facts], [f["taps"]["blue cube"] for f in facts], [int(f["moved"] == "red cube") for f in facts],
                  [list(HOMES).index(f["home"][f["moved"]]) for f in facts]):
            y, right = np.array(y), []
            for i, j in pairs:
                count = np.zeros((64, 4))
                np.add.at(count, (cell[half, i] * 8 + cell[half, j], y[half]), 1)
                right.append((count.argmax(1)[cell[~half, i] * 8 + cell[~half, j]] == y[~half]).mean())
            chance = np.bincount(y).max() / n
            out.append((max(right) - chance) / np.sqrt(chance * (1 - chance) / (n / 2)))         # in standard errors
        return out
    old = best(True, remember)
    assert old[0] > 20 and old[3] > 20 and max(old[1:3]) < 4, old                               # this test does find the old clues
    assert max(best(False, remember)) < 4
    first = lambda s: str(remember_long(s, "yam")["steps"][0])  # noqa: E731                       and the extra skills of long tasks say nothing either
    seeds = range(1000, 4000)
    what, y = np.array([first(s).split("'")[1] for s in seeds]), np.array([list(HOMES).index(f["home"][f["moved"]]) for f in (remember(s, "yam")["facts"] for s in seeds)])
    half = np.arange(len(y)) % 2 == 0
    guess = {w: np.bincount(y[half & (what == w)]).argmax() for w in np.unique(what)}
    assert np.mean([guess[w] == k for w, k in zip(what[~half], y[~half])]) < 0.25 + 4 * np.sqrt(0.25 * 0.75 / 1500)


def test_scrambled_episodes_fit_together():
    """New shifts: a hand at an object and a cube on the mat or in the hand move with it, a resting hand does not, and nothing keeps the old shift."""
    import scramble as X
    rng, start = np.random.default_rng(0), np.array([-0.2, 0.3, 0.2])
    home = np.array([[-0.06, 0.09], [-0.06, -0.27], [0.08, 0.0]])
    for _ in range(20):
        old, new = rng.uniform(-0.01, 0.01, (2, 3, 2))
        at = np.concatenate([home + old, np.full((3, 1), 0.02)], 1)
        hand = np.stack([start, at[0], at[0] + [0, 0, 0.1], at[2] + [0, 0, 0.1], at[2], at[2] + [0, 0, 0.1], start])
        places = np.repeat(at[None], 7, 0)
        places[2:5, 0] = hand[2:5]
        places[5:, 0] = at[2]
        hands = np.zeros((7, 22))
        hands[:, 0], hands[:, 1:4] = 1, hand
        p, h = X.move(places, hands, new - old)
        assert np.allclose(p[:, 2, :2], home[2] + new[2]) and np.allclose(p[:, 1, :2], home[1] + new[1]) and np.allclose(p[0, 0, :2], home[0] + new[0])
        assert np.allclose(p[4:, 0, :2], home[2] + new[2]) and np.allclose(h[[1, 4], 1:3], home[[0, 2]] + new[[0, 2]], atol=1e-6)
        assert np.allclose(h[[0, 6]], hands[[0, 6]]) and np.allclose(p[2:5, 0], h[2:5, 1:4], atol=1e-6) and np.allclose(p[..., 2], places[..., 2])
        assert (h[:, 11:] == 0).all()
        seen = X.on_picture(places)
        found = np.concatenate([np.full((7, 3, 1), 0.9), seen, np.full((7, 3, 2), 0.1)], -1)
        found[3, 1, 1] = 0.99                                                                    # a wrong box
        got = X.boxes(found.reshape(7, -1), places, p).reshape(7, 3, 5)
        assert got[3, 1, 1] == np.float32(0.99) and np.allclose(V.on_table(got[0, :, 1], got[0, :, 2]), home + new, atol=1e-4)


def test_split_finds_the_question_and_not_a_shuffled_one():
    s = made_up()
    s.robots = ["a", "b"]
    M_mem, M_eyes = M.MEMORIES, M.EYES
    M.MEMORIES, M.EYES = ["mem"], []
    old, M.INPUT = M.INPUT, "mem"
    try:
        got = s.split(shuffles=4)
    finally:
        M.MEMORIES, M.EYES, M.INPUT = M_mem, M_eyes, old
    row = dict(zip(got["steps"], got["models"]["mem"]["share"]))
    assert row["phase"] > 0.2 and row["start"] > 0.1 and row["robot x phase"] < 0.03
    assert got["models"]["mem"]["null"][2] < 0.03


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed", name, flush=True)
