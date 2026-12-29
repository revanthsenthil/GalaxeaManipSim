"""Tests for the skill library, its math and the latent recorder. Needs an NVIDIA GPU: python -m pytest tests/test_skills.py"""
import json

import numpy as np
import pytest

from galaxea_sim.lab import library, skill_math
from galaxea_sim.lab.env import LabEnv
from galaxea_sim.lab.library import Hands, Plan, PlanEpisode, PlanError
from galaxea_sim.lab.rollout import run_batch


@pytest.fixture(scope="module")
def env():
    task = library.load_task("count_and_sort")
    return LabEnv(dict(task["scene"], robot="franka"), quality="fast", robot="franka")


def run(env, steps, seed=1, **kw):
    env.reset(seed=seed)
    ep = PlanEpisode(env, seed, steps, **kw)
    for _ in ep.run():
        pass
    return ep


def check(env, steps):
    env.reset(seed=1)
    hands = Hands(0)
    hands.start(env)
    return Plan(env, steps).check(hands)


@pytest.mark.parametrize("steps,problem", [
    ([{"fly": "red cube"}], "no skill"), ([{"tap": "banana"}], "no 'banana'"), ([{"put": ["red cube"]}], "also needs"),
    ([{"grasp": "red cube"}], "needs: aimed red cube"), ([{"lift": "red cube"}], "needs: held red cube"),
    ([{"pick": "red cube"}, {"pick": "blue cube"}], "free hand"), ([{"pick": "red cube"}, {"tap": "blue cube"}], "free hand"),
    ([{"pick": "red cube"}, {"hand_over": "red cube"}], "does not have two arms"), ([{"put": ["red cube", "red cube"]}], "on itself"),
    ([{"repeat": {"times": 2, "steps": [{"pick": "red cube"}]}}], "needs"), ([{"tap": ["red cube", 3]}], "tap takes")])
def test_plans_that_cannot_work_are_refused_before_moving(env, steps, problem):
    with pytest.raises(PlanError, match=problem):
        check(env, steps)


def test_facts_follow_the_plan(env):
    assert check(env, [{"pick": "red cube"}]) == {"held red cube"}
    assert not check(env, [{"pick": "red cube"}, {"place": ["red cube", "red mat"]}, {"tap": "blue cube"}])


def test_every_task_is_valid_for_its_robots():
    for name in library.list_tasks():
        task = library.load_task(name)
        robot = task.get("robots", [task["scene"]["robot"]])[0]
        e = LabEnv(dict(task["scene"], robot=robot), quality="fast", robot=robot)
        assert check(e, task["steps"]) == set(), name
    with pytest.raises(PlanError, match="not for the franka"):
        library.load_task("two_way_haul", "franka")


def test_small_skills_make_a_pick_and_place(env):
    ep = run(env, [{"reach": "red cube"}, {"grasp": "red cube"}, {"lift": "red cube"}, {"move_over": ["red cube", "red mat"]},
                   {"lower": ["red cube", "red mat"]}, {"release": "red cube"}, {"retreat": "red cube"}])
    assert ep.result["success"], ep.result
    spans = [(e["first"], e["step"]) for e in ep.log if "skill" in e]
    assert all(b == c for (_, b), (c, _) in zip(spans, spans[1:]))  # no step without a label


def test_long_task_and_its_order(env):
    ep = run(env, library.load_task("count_and_sort")["steps"])
    assert ep.result["success"], ep.result
    taps = [e["prompt"] for e in ep.log if e.get("skill") == "tap" and e["met"]]
    assert taps == ["tap the red cube"] * 3 + ["tap the blue cube"] * 2


def test_put_goes_on_after_a_drop(env):
    """Take the cube out of the hand while it is carried: the next try must start again from where the cube is."""
    env.reset(seed=1)
    ep, dropped = PlanEpisode(env, 1, [{"put": ["red cube", "red mat"]}]), False
    for p in ep.run():
        if not dropped and p["prompt"].startswith("carry"):
            env.move_object("red cube", 0.42, 0.15)
            dropped = True
    failed = [e for e in ep.log if "skill" in e and not e["met"]]
    assert dropped and failed and ep.result["success"], (failed, ep.result)
    assert [e["tries"] for e in ep.log if e.get("unit") == "put"] == [2]


def test_a_driver_replaces_one_skill(env):
    """Any policy with reset and act can do a skill. This one does nothing, so its skill must fail and be named."""
    class Idle:
        said = []

        def reset(self, env, goal=None):
            pass

        def act(self, env, sentence):
            self.said.append(sentence)
            return env.hold_action if len(self.said) % 20 else None
    ep = run(env, [{"tap": "blue cube"}, {"put": ["red cube", "red mat"]}], attempts=2, drivers=dict(pick=Idle()))
    assert not ep.result["success"] and ep.result["steps_done"] == 1 and "pick" in ep.result["reason"]
    assert set(Idle.said) == {"pick up the red cube"}


def test_math(tmp_path):
    assert skill_math.chain([0.9, 0.8]) == pytest.approx(0.72)
    assert skill_math.with_tries(0.5, 3) == pytest.approx(0.875)
    assert skill_math.mean_tries(0.5, 3) == pytest.approx(1.75)
    rng, tries = np.random.default_rng(0), 3
    wins = [any(rng.random(2).max() < 0.8 for _ in range(tries)) for _ in range(20000)]  # a unit of two skills, each 0.8
    assert np.mean(wins) == pytest.approx(skill_math.with_tries(skill_math.chain([0.8, 0.8]), tries), abs=0.01)
    b, r, tries = 0.1, 0.7, 4
    got = skill_math.impossible_share((1 - b) * r, (1 - b) * skill_math.with_tries(r, tries), tries)
    assert got == pytest.approx((b, r), abs=1e-4)
    unit = lambda ok, n: dict(unit="put", met=ok, tries=n, step=1)  # noqa: E731
    for i, (ok, log) in enumerate([(True, [unit(True, 1), unit(True, 2)]), (False, [unit(True, 1), unit(False, 4)])]):
        (tmp_path / f"ep{i}").mkdir()
        (tmp_path / f"ep{i}" / "result.json").write_text(json.dumps(dict(success=ok, error=None, log=log)))
    m = skill_math.measure([tmp_path])
    assert (m["unit_one_try"]["rate"], m["unit_all_tries"]["rate"], m["tasks"]["rate"]) == (0.5, 0.75, 0.5)
    assert m["task_model"]["measured_units"] == pytest.approx(0.75 ** 2, abs=1e-3)


def test_batch_and_latent_record(env, tmp_path):
    from galaxea_sim.lab.latent.record import record
    from galaxea_sim.lab.latent.tasks import remember
    steps = [{"tap": "blue cube"}, {"tap": "blue cube"}, {"put": ["red cube", "red mat"]}]
    out, summary = run_batch(env, None, "test", 1, 1, "none", tmp_path / "run", make_episode=lambda s: PlanEpisode(env, s, steps))
    assert summary["successes"] == 1, summary
    record(env, out / "ep_000" / "episode.h5", tmp_path / "rec")
    facts, views = json.loads((tmp_path / "rec" / "facts.json").read_text()), np.load(tmp_path / "rec" / "views.npz")
    assert len(facts["rows"]) == len(views["steps"]) == len(views["state"]) == len(views["image_head"])
    assert facts["rows"][0]["taps on the blue cube"] == "0" and facts["rows"][-1]["taps on the blue cube"] == "2"
    assert facts["rows"][0]["where it started"] == "none yet" and facts["rows"][-1]["where it started"] in ("left", "far left")
    a, b = remember(7, "yam"), remember(7, "franka")
    assert a["steps"] == b["steps"] and a["facts"] == b["facts"]


def test_new_small_skills_and_their_checks(env):
    ep = run(env, [{"circle": "red cube"}, {"wave": 2}, {"shake_it": ["red cube", 2]}, {"show_it": "blue cube"}])
    assert ep.result["success"], ep.result["reason"]
    t = np.linspace(0, 4 * np.pi, 80)
    assert library._swings(0.05 * np.sin(t), 0.02) >= 3 and library._swings(0.005 * np.sin(t), 0.02) == 0  # too small a move does not count


def test_long_memory_tasks_keep_the_questions(env):
    from galaxea_sim.lab.latent.tasks import remember, remember_long
    for seed in range(1000, 1030):
        a, b = remember(seed, "yam"), remember_long(seed, "yam")
        taps = lambda t: [s for s in t["steps"] if "repeat" in s]  # noqa: E731
        assert a["facts"] == b["facts"] and taps(a) == taps(b) and len(b["steps"]) >= len(a["steps"]) + 3
        assert b["steps"][-1] == {"put_back": a["facts"]["moved"]}


# ---- jointed things and the skills that use them ----
@pytest.fixture(scope="module")
def drawer_env():
    objects = [dict(id="drawer", x=0.59, y=0.0, at=0.05), dict(id="knob", x=0.46, y=-0.20), dict(id="red_cube", x=0.44, y=0.22)]
    return LabEnv(dict(name="jointed", robot="franka", objects=objects), quality="fast", robot="franka")


def shove(env, item, force, seconds=0.5):
    for _ in range(int(seconds * env.physics.physics_hz)):
        env._body(item).add_force_at_point(force, item["actor"].get_pose().p)
        env.advance(1 / env.physics.physics_hz)


def test_a_drawer_only_slides_and_a_knob_only_turns(drawer_env):
    env = drawer_env
    env.reset()
    drawer, knob = env.find("drawer"), env.find("knob")
    env.advance(1)
    assert env.joint_at(drawer) == pytest.approx(0.05, abs=1e-3)  # friction holds it
    shove(env, drawer, [-1.5, 0, 0])
    assert env.joint_at(drawer) == pytest.approx(0.05, abs=2e-3)  # less than its 3 N of friction
    shove(env, drawer, [-10, 30, 30])
    rel = drawer["anchor"].inv() * drawer["actor"].get_pose()
    assert env.joint_at(drawer) == pytest.approx(0.12, abs=3e-3) and np.abs(rel.p[1:]).max() < 2e-3 and abs(rel.q[0]) > 0.9999  # its end stop
    shove(env, knob, [5, 5, 5])
    rel = knob["anchor"].inv() * knob["actor"].get_pose()
    assert np.abs(rel.p).max() < 2e-3 and rel.to_transformation_matrix()[2, 2] > 0.999


def test_joints_survive_restore_move_hide_and_remove(drawer_env):
    env = drawer_env
    env.reset()
    n = len(env._scene.entities)
    shove(env, env.find("drawer"), [-10, 0, 0])
    env.advance(0.3)
    info, obs, at = env._get_reset_info(), env._get_obs(), env.joint_at(env.find("drawer"))
    env.reset()
    assert env.joint_at(env.find("drawer")) == pytest.approx(0.05, abs=1e-3) and len(env._scene.entities) == n
    env.restore(info, obs["object_dict"], obs["sim_state"], obs["upper_body_action_dict"])
    env.advance(0.5)
    assert env.joint_at(env.find("drawer")) == pytest.approx(at, abs=2e-3)
    env.hide_object("drawer")
    env.advance(0.2)
    assert env.is_hidden(env.find("drawer")) and env.is_hidden(env.find("drawer")["shell"])
    env.move_object("drawer", 0.57, 0.03)
    env.advance(0.3)
    assert env.joint_at(env.find("drawer")) == pytest.approx(at, abs=2e-3) and env.find("drawer")["shell"]["actor"].get_pose().p[1] == pytest.approx(0.03, abs=1e-4)
    env.remove_object("drawer")
    assert len(env._scene.entities) == n - 2


@pytest.mark.parametrize("steps,problem", [
    ([{"open_drawer": "red cube"}], "needs a drawer"), ([{"turn_knob": ["drawer", 30]}], "needs a knob"), ([{"pick": "drawer"}], "not something to pick up"),
    ([{"insert_in": ["red cube", "drawer"]}], "with a hole"), ([{"pull": ["drawer", 0.05]}], "needs: held drawer handle"), ([{"put_in_drawer": ["red cube", "red cube"]}], "on itself")])
def test_wrong_uses_of_jointed_things_are_refused(drawer_env, steps, problem):
    with pytest.raises(PlanError, match=problem):
        check(drawer_env, steps)


def test_closed_drawer_takes_nothing_and_says_so(drawer_env):
    ep = run(drawer_env, [{"close_drawer": "drawer"}, {"put": ["red cube", "drawer"]}], attempts=2)
    assert ep.result["steps_done"] == 1 and "is not open" in ep.result["reason"], ep.result


def test_put_in_drawer_and_turn_knob(drawer_env):
    ep = run(drawer_env, [{"put_in_drawer": ["red cube", "drawer"]}, {"turn_knob": ["knob", -40]}, "home"])
    env = drawer_env
    assert ep.result["success"], ep.result
    assert env.joint_at(env.find("drawer")) < 0.01 and np.rad2deg(env.joint_at(env.find("knob"))) == pytest.approx(-40, abs=10)
    assert env.goal_met(dict(object="red_cube", dest="drawer", slot=None))
    assert {"pull", "twist"} <= {e["skill"] for e in ep.log if "skill" in e and e["met"]}


def test_small_skills_that_work_something_loose():
    from galaxea_sim.lab.drills import DRILLS, SCENES
    env = LabEnv(dict(name="loose", robot="franka", objects=SCENES["holder"] + [dict(id="standing_block", x=0.46, y=-0.24)]), quality="fast", robot="franka")
    ep = run(env, [*DRILLS["insert_in"], {"tip_over": "standing block"}])
    assert ep.result["success"], ep.result
    peg, holder, block = (env._box_frame(env.find(n)) for n in ("wooden peg", "holder", "standing block"))
    assert np.abs(peg.p[:2] - holder.p[:2]).max() < 0.01 and peg.p[2] < holder.p[2] + 0.05  # down in the hole, not on the rim
    assert block.to_transformation_matrix()[2, 2] < 0.5
    env.move_object("wooden peg", 0.40, 0.0)
    env._set_velocity(env.find("wooden peg"), np.zeros(6))
    assert not env.goal_met(dict(object="wooden_peg", dest="holder", slot=None), held=set())


def test_a_check_sees_a_motion_that_was_not_done(drawer_env):
    """Standing still is not opening, and a drawer pulled 3 cm is not open."""
    env = drawer_env
    env.reset()
    ep = PlanEpisode(env, 1, [{"open_drawer": "drawer"}])
    handle = env.find("drawer")["handle"]
    ok = library.SKILLS["open_drawer"].ok
    assert not ok(ep, ep._now(), handle)  # it starts 5 cm open
    env.find("drawer")["actor"].set_pose(env.find("drawer")["anchor"] * env._joint_pose(env.find("drawer"), 0.09))
    assert ok(ep, ep._now(), handle)
