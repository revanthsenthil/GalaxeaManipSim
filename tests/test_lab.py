"""Tests for the X-Mem simulator. Needs an NVIDIA GPU: python -m pytest tests/test_lab.py (about a minute)."""
import json

import h5py
import numpy as np
import pytest

from galaxea_sim.lab import bench, catalog, demos, rollout
from galaxea_sim.lab.env import LabEnv
from galaxea_sim.lab.episode import Episode
from galaxea_sim.lab.instructions import InstructionError, parse
from galaxea_sim.lab.scene import load_scene, validate
from galaxea_sim.lab.skills import make_policy


@pytest.fixture(scope="module")
def env():
    return LabEnv("cube_bowl", quality="fast")


@pytest.fixture(autouse=True)
def fresh(request):
    if "env" in request.fixturenames:
        env = request.getfixturevalue("env")
        env.scene_spec = load_scene("cube_bowl")
        env.reset()


def names(env, text):
    label = {it["key"]: it["name"] for it in env.items}
    return [(label[g["object"]], label[g["dest"]], g["slot"]) for g in parse(text, env.items)]


@pytest.mark.parametrize("text", [
    "put the red cube in the yellow basket", "Pick up the red cube and place it in the basket.",
    "please put red cube into the basket", "place the cube inside the yellow basket"])
def test_wordings(env, text):
    assert names(env, text) == [("red cube", "yellow basket", None)]


def test_multi_step_and_shared_destination(env):
    env.add_object("blue_cube", 0.45, -0.25)
    both = [("red cube", "yellow basket", None), ("blue cube", "yellow basket", None)]
    assert names(env, "put the red cube and the blue cube in the basket") == both
    assert names(env, "put everything in the basket") == both
    assert names(env, "put the red cube in the basket, then stack the blue cube on the red cube")[1] == ("blue cube", "red cube", None)


def test_slots():
    env = LabEnv("xmem_kit", quality="fast")
    assert names(env, env.scene_spec["instruction"]) == [("orange cube", "tray", "A"), ("blue cube", "tray", "B"), ("green cube", "tray", "C")]
    with pytest.raises(InstructionError, match="which slot"):
        parse("put the blue cube on the tray", env.items)


@pytest.mark.parametrize("text,problem", [
    ("put the banana in the basket", "no object called"), ("put the red cube in the oven", "no place called"),
    ("put the red cube", "where"), ("", "empty"), ("put the red cube in the red cube", "not a container"),
    ("put the red cube on the red cube", "itself")])
def test_bad_instructions_are_refused(env, text, problem):
    with pytest.raises(InstructionError, match=problem):
        parse(text, env.items)


def test_ambiguous_name_is_refused(env):
    env.add_object("blue_cube", 0.45, -0.25)
    with pytest.raises(InstructionError, match="more than one"):
        parse("put the cube in the basket", env.items)


def test_add_move_remove(env):
    a, b = env.add_object("green_cube", 0.45, -0.2), env.add_object("green_cube", 0.45, -0.3)
    assert (a["name"], b["name"]) == ("green cube", "green cube 2")
    env.move_object("green cube 2", 0.6, -0.3)
    env.advance(0.5)
    p = env.find("green cube 2")["actor"].get_pose().p
    assert np.allclose(p, [0.6, -0.3, env.table_top_z + 0.02], atol=0.002)
    env.remove_object("green cube")
    with pytest.raises(KeyError):
        env.find("green cube")


def test_every_catalog_object_rests_on_the_table(env):
    env.scene_spec = load_scene("empty")
    for object_id, spec in catalog.catalog().items():
        env.reset()
        item = env.add_object(object_id, 0.5, 0.0)
        env.advance(1.0)
        frame = env._box_frame(item)
        assert abs(frame.p[2] - item["size"][2] / 2 - env.table_top_z) < 0.006, object_id
        assert np.linalg.norm(frame.p[:2] - [0.5, 0]) < (0.05 if spec.shape in ("sphere",) else 0.01), object_id
        assert env._body(item).get_mass() == pytest.approx(spec.mass, rel=1e-3)


def test_clicks_land_where_they_point(env):
    for name in ("scene", "head"):
        cam, p = env.camera(name), np.array([0.6, 0.1, env.table_top_z])
        ext = cam.get_extrinsic_matrix()
        uvw = cam.get_intrinsic_matrix() @ (ext[:3, :3] @ p + ext[:3, 3])
        assert np.allclose(env.table_point(name, uvw[0] / uvw[2] / cam.width, uvw[1] / uvw[2] / cam.height), p[:2], atol=1e-4)
    assert env.table_point("scene", 0.02, 0.02) is None


def test_goal_check(env):
    env.goals = parse("put the red cube in the basket", env.items)
    assert not env._get_info()["success"]
    f = env._box_frame(env.find("yellow basket"))
    env.find("red cube")["actor"].set_pose(type(f)([f.p[0], f.p[1], env.table_top_z + 0.05]))
    env.advance(1.0)
    assert env._get_info()["success"]


def test_same_seed_and_episode_file(env, tmp_path):
    """Repeating a run gives the same start and outcome. Contacts are only identical to the last digit when the whole
    batch is repeated in a new process, because PhysX keeps state between episodes."""
    ends = []
    for run in range(2):
        env.reset(seed=3)
        start = env.get_object_dict()["red_cube"]
        ep = Episode(env, make_policy("scripted", 3), "put the red cube in the basket")
        for _ in ep.run():
            pass
        ends.append((ep.result["success"], ep.result["steps"], env.get_object_dict()["red_cube"], start))
        path = ep.save(tmp_path / f"{run}.h5")
    assert ends[0][:2] == ends[1][:2] and np.allclose(ends[0][3], ends[1][3], atol=1e-4)
    demo = demos.load_demo(path)
    assert len(demo) == ends[1][1] + 1 and demo.success == ends[1][0]
    for t, _ in demos.play(env, demo, "exact"):
        pass
    assert np.allclose(env.get_object_dict()["red_cube"], ends[1][2], atol=1e-5)
    report = demos.compare_physics(env, demo)
    assert report["same_outcome"], report


def test_events_and_hidden_objects_keep_one_object_list(tmp_path):
    spec = load_scene("cube_bowl")
    spec["events"] = [dict(step=5, do="remove", object="red cube"), dict(step=20, do="show", object="red cube", x=0.5, y=0.25)]
    env = LabEnv(spec, quality="fast")
    ep = Episode(env, make_policy("scripted"), spec["instruction"], max_steps=30, attempts=1)
    for _ in ep.run():
        pass
    z = [s["object_dict"]["red_cube"][2] for s in ep.steps]
    assert z[2] > 0.7 and z[10] < -1 and z[25] > 0.6
    ep.save(tmp_path / "e.h5")


def test_batch_counts_crashes_as_failures(env, tmp_path):
    def factory(seed):
        if seed == 2:
            raise RuntimeError("boom")
        return make_policy("scripted", seed)
    out, s = rollout.run_batch(env, factory, "put the red cube in the basket", 2, 1, "none", tmp_path / "r", say=lambda m: None)
    assert s["scored"] == 2 and s["errors"] == 1 and s["successes"] <= 1
    assert "boom" in (out / "ep_001" / "error.txt").read_text()
    with h5py.File(out / "ep_000" / "episode.h5") as f:
        assert json.loads(f.attrs["meta_json"])["seed"] == 1


def test_import_mesh_keeps_a_cup_hollow(tmp_path, monkeypatch):
    import trimesh
    monkeypatch.setattr(catalog, "USER_DIR", tmp_path / "objects")
    cup = trimesh.creation.annulus(0.030, 0.036, 0.09)
    base = trimesh.creation.cylinder(0.036, 0.006)
    base.apply_translation([0, 0, -0.042])
    trimesh.util.concatenate([cup, base]).export(tmp_path / "cup.stl")
    spec = catalog.import_mesh(tmp_path / "cup.stl", "test cup", mass=0.2, kind="container", out_dir=tmp_path / "objects")
    hulls = trimesh.load(tmp_path / "objects" / "test_cup" / "collision.glb")
    assert sum(g.convex_hull.volume for g in hulls.geometry.values()) < 0.6 * np.pi * 0.036 ** 2 * 0.09
    assert np.allclose(spec.size, [0.072, 0.072, 0.09], atol=0.002)
    with pytest.raises(ValueError, match="m across"):
        big = trimesh.creation.box([50, 50, 50])
        big.export(tmp_path / "big.stl")
        catalog.import_mesh(tmp_path / "big.stl", out_dir=tmp_path / "objects")
    with pytest.raises(ValueError, match="built-in"):
        catalog.import_mesh(tmp_path / "cup.stl", "red cube", out_dir=tmp_path / "objects")


def test_bad_scene_files_are_refused():
    for bad, match in ((dict(robott="r1lite"), "unknown scene fields"), (dict(robot="robot9"), "robot must be one of"),
                       (dict(objects=[dict(id="red_cube")]), "missing"), (dict(events=[dict(do="explode", object="x", step=1)]), "event")):
        with pytest.raises(ValueError, match=match):
            validate(bad)


def test_physics():
    r = bench.run()
    assert r["control_rate_hz"] == 15
    assert r["stack_drift_mm"] < 0.5 and r["impact_penetration_mm"] < 0.5 and r["fall_time_error_ms"] < 3
    assert r["friction_slide_mm_at_90pct"] < 0.5 and r["friction_slide_mm_at_110pct"] > 10
    assert r["arm_tracking_error_deg"] < 0.5
    for k in ("grasp_light_50g", "grasp_heavy_500g", "grasp_off_center_350g"):
        assert not r[k]["dropped"] and r[k]["slip_mm"] < 1 and r[k]["fingers_off_center_mm"] < 1, (k, r[k])
        assert r[k]["finger_force_n"] == pytest.approx(40, rel=0.1)
