"""Tests for the latent variants. Needs torch (GalaxeaVLA's environment), no simulator: python tests/test_variants.py"""
import sys
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:  # the simulator environment has no torch
    import pytest
    pytest.skip("needs torch", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).parents[1] / "galaxea_sim" / "lab" / "latent"))
import variants as V  # noqa: E402


def some(n=6, dim=12, robots=3):
    rng, eps = np.random.default_rng(0), []
    for i in range(n):
        t = 30 + i
        eps.append(dict(x=rng.normal(size=(t, dim)).astype(np.float32), y=rng.integers(0, 3, (t, 5)), who=i % robots, seed=i // robots, robot=str(i % robots),
                        moment=np.arange(t), held=np.arange(t) > 10))
    return eps


def test_every_variant_learns_and_never_looks_ahead_or_at_padding():
    eps = some()
    for kind in V.KINDS:
        torch.manual_seed(0)
        net = V.make(kind, 12, [3] * 5, 3)
        net, _ = V.fit(net, eps, eps, 0, "cpu", steps=40)
        b = V.batch(eps, "cpu")
        with torch.no_grad():
            a = net.latent(b["x"], b["who"])[0]
            assert a.shape == (6, 35, V.SIZE), kind
            x = b["x"].clone()
            x[:, 20:] += 3 * torch.randn(12)
            c = net.latent(x, b["who"])[0]
        assert torch.allclose(a[:, :20], c[:, :20], atol=1e-5), kind
        assert not torch.allclose(a[:, 20:], c[:, 20:], atol=1e-3), kind
        V.vectors(net, eps, "cpu")
        assert np.allclose(eps[0]["h"], a[0, :30].numpy(), atol=1e-4), kind


def test_readers_find_what_is_there():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, (900, 2))
    a = np.concatenate([np.eye(3)[y[:, 0]] + 0.1 * rng.normal(size=(900, 3)), rng.normal(size=(900, 5))], 1)
    said = V.readers(a[:600], y[:600].T, [np.ones(600, bool)] * 2, "cpu")(a[600:])
    assert (said[0] == y[600:, 0]).mean() > 0.95 and (said[1] == y[600:, 1]).mean() < 0.5


def test_keyframes_keep_only_eight():
    net = V.make("keyframes", 12, [3] * 5, 3).eval()
    x = torch.randn(1, 60, 12)
    with torch.no_grad():
        worth = net.worth(net.project(x))[0, :, 0]
        a = net.keep_best(net.project(x))
        drop = int(worth.argmin())  # the least useful moment: forgotten by the end, once eight better ones came
        x[0, drop] += 0.0
        z = net.project(x)
        z[0, drop] = z[0, drop] * -1 if net.worth(z * -1)[0, drop, 0] < worth.topk(8).values[-1] else z[0, drop]
        assert torch.allclose(net.keep_best(z)[0, -1], a[0, -1], atol=1e-5)


def test_objects_and_hands_mean_the_same_on_every_robot():
    assert np.allclose(V.on_table(0.34, 0.61), [-0.05, -0.28], atol=0.03) and np.allclose(V.on_table(0.58, 0.57), [0.09, 0.0], atol=0.03)
    found = np.zeros((3, 20))
    found[:, 0], found[0, 1:3], found[1:, 1:3] = [0.6, 0.1, 0.6], [0.34, 0.61], [0.58, 0.57]
    got = V.objects(found)
    assert list(got[:, 0]) == [1, 0, 1] and np.allclose(got[1, 1:3], got[0, 1:3]) and got[2, 2] > -0.05  # out of sight: the last place
    a = np.random.default_rng(0).normal(size=(5, 22))
    b = a.copy()
    b[:, 7:10] *= -1
    assert np.allclose(V.same_for_all(a), V.same_for_all(b))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed", name, flush=True)
