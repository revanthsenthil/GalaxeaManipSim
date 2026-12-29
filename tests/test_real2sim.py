"""The simulated copy of the lab's YAM table."""
import numpy as np
import pytest

from galaxea_sim.lab.robot_build import built

C, D = np.cos(0.8), np.sin(0.8)
CALIB = dict(
    room=dict(R=[[0.0, -C, D], [-1.0, 0.0, 0.0], [0.0, -D, -C]], t=[-0.1, 0.0, 1.35], f=600.0),
    hand=dict(R=[[0.0, -0.5, 0.866], [-1.0, 0.0, 0.0], [0.0, -0.866, -0.5]], t=[-0.05, 0.0, 0.08], f=430.0),
    table=0.728, offset=[0.1, 0.0, 0.0], green_yaw=0.0)
REST = [0.0, 0.6, 0.6, 0.0, 0.0, 0.0, 1.0] * 2


@pytest.fixture(scope="module")
def bench():
    if not built("yam_real"):
        pytest.skip("build it first: python -m galaxea_sim.lab robots --build yam_real")
    from galaxea_sim.lab.real2sim.bench import YamBench
    return YamBench(CALIB, plate=np.full((480, 640, 3), 200, np.uint8))


def test_state_goes_in_and_out(bench):
    bench.reset(REST, (0.45, 0.2), (0.45, 0.0))
    assert np.allclose(bench.state, REST, atol=0.02)


def test_blocks_rest_and_stack(bench):
    bench.reset(REST, (0.45, 0.2), (0.45, 0.0))
    for _ in range(20):
        bench.step(REST)
    assert abs(bench.block("orange").p[2] - 0.748) < 0.003 and not bench.stacked
    bench.place("orange", 0.45, 0.0, z=0.728 + 0.04)
    for _ in range(20):
        bench.step(REST)
    assert bench.stacked


def test_pictures(bench):
    bench.reset(REST, (0.45, 0.2), (0.45, 0.0))
    v, p = bench.look(), bench.look(real_background=True)
    assert all(im.shape == (480, 640, 3) for im in v.values())
    assert (p["top"] == 200).mean() > 0.3 and (v["top"] == 200).mean() < 0.05  # the photo is behind everything
    assert np.array_equal(v["left"], p["left"])


def test_pixel_to_table_and_back(bench):
    xy, r = np.array([0.45, 0.1]), CALIB["room"]
    y = (np.array([*xy, CALIB["table"] + 0.02]) - r["t"]) @ np.array(r["R"])
    assert np.allclose(bench.on_table(320 + r["f"] * y[0] / y[2], 240 + r["f"] * y[1] / y[2]), xy, atol=1e-6)


def test_speed_limit():
    from galaxea_sim.lab.real2sim import policy
    assert abs(policy.SPEED * 30 - 0.5) < 1e-9
