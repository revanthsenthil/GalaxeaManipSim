"""Tests for the memory layers. Needs torch (GalaxeaVLA's environment), no simulator: python tests/test_latent.py"""
import sys
from pathlib import Path

import numpy as np

try:
    import torch  # noqa: F401
except ImportError:  # the simulator environment has no torch
    import pytest
    pytest.skip("needs torch", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).parents[1] / "galaxea_sim" / "lab" / "latent"))


def test_fast_weights_at_once_equal_step_by_step():
    import torch
    from memory import recall, recall_by_steps
    torch.manual_seed(0)
    k, v, q = (torch.randn(2, 40, 8, dtype=torch.float64) for _ in range(3))
    w, f = (torch.rand(2, 40, dtype=torch.float64) for _ in range(2))
    assert torch.allclose(recall(k, v, q, w, f), recall_by_steps(k, v, q, w, f), atol=1e-10)


def test_memories_never_look_ahead():
    import torch
    from memory import KINDS, Memory
    x = torch.randn(1, 30, 16)
    y = x.clone()
    y[:, 20:] += 1
    for kind in KINDS:
        net = Memory(kind, 16, [3, 2]).eval()
        a, b = net(x)[0], net(y)[0]
        assert torch.allclose(a[:, :20], b[:, :20], atol=1e-6) and not torch.allclose(a[:, 20:], b[:, 20:]), kind


def test_probe_finds_what_is_there_and_not_what_is_not():
    from memory import QUESTIONS, probe
    rng = np.random.default_rng(0)

    def episode(seed):
        y = np.stack([rng.integers(0, 3, 50) for _ in QUESTIONS], 1)
        x = rng.normal(size=(50, 20))
        x[:, 0] += 6 * y[:, 0]
        return dict(seed=seed, x=x.astype(np.float32), y=y, rows=[{"object in play": "red cube"}] * 50)
    scores, _ = probe([episode(i) for i in range(20)], [episode(i) for i in range(10)], "x", "cpu")
    assert scores[QUESTIONS[0]]["right"] > 0.95 and scores[QUESTIONS[1]]["right"] < 0.45


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed", name)
