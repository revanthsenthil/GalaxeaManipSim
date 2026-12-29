"""Tests for the robots built by `python -m galaxea_sim.lab robots --build`. A robot that is not built is skipped.
One robot at a time is a good way to run them side by side: python -m pytest tests/test_robots.py -k franka"""
import sys
from pathlib import Path

import numpy as np
import pytest

from galaxea_sim.lab import demos
from galaxea_sim.lab.env import LabEnv
from galaxea_sim.lab.episode import Episode
from galaxea_sim.lab.robot_build import BUILDERS, built
from galaxea_sim.lab.robots import SPECS
from galaxea_sim.lab.scene import validate
from galaxea_sim.lab.skills import make_policy

SCENES = dict(franka="stack", widowx="tidy", yam="pass_over", ur5="two_hand_carry", galbot="table_to_low", agibot="low_to_table",
              tienkung="side_to_side")


@pytest.fixture(scope="module", params=[r for r in BUILDERS if r in SCENES])
def env(request):
    if not built(request.param):
        pytest.skip(f"{request.param} is not built")
    return LabEnv(SCENES[request.param], quality="fast")


def test_each_scene_names_its_robot(env):
    assert env.lab_robot == env.spec.name and SCENES[env.lab_robot] == env.scene_spec["name"]
    assert {c.name for c in env.cameras} == {"head"} | {f"{s}_hand" for s in env.arm_sides}


def test_holds_still_and_moves_its_fingers(env):
    env.reset()
    start, hold = env.robot.get_qpos().copy(), env.hold_action
    arms = [i for s in env.arm_sides for i in getattr(env, f"{s}_arm_joint_indices")]
    for wanted in (1.0, 0.0):
        action = hold.copy()
        action[len(env.left_arm_joint_indices)], action[-1] = np.array(env.max_open) * wanted
        for _ in range(30):
            env.step(action)
        for side, limit in zip(("left", "right"), env.max_open):
            if side in env.arm_sides:
                fingers = env.robot.get_qpos()[getattr(env, f"{side}_gripper_joint_indices")]
                assert np.allclose(np.abs(fingers), limit * wanted, atol=0.002)
    assert np.abs(env.robot.get_qpos() - start)[arms].max() < 0.01


def test_body_goes_where_it_is_told(env):
    if env.body is None:
        pytest.skip("no moving body")
    env.reset()
    home = env.body.home
    goal = dict(height=home["height"] - 0.10, lean=home["lean"] + 0.15)
    arms, start, end = env.hold_action[:env.controller.action_dim], env.body_joints(), env.body_joints(**goal)
    for k in range(60):
        env.step(np.concatenate([arms, start + (end - start) * min(1, k / 40)]))
    assert np.abs(env.robot.get_qpos()[env.torso_joint_indices] - end).max() < 0.02
    with pytest.raises(ValueError, match="cannot move"):
        env.body.joints(wings=1.0)


def test_does_its_task_and_plays_it_back(env, tmp_path):
    env.reset(seed=1)
    ep = Episode(env, make_policy("scripted", 1), env.scene_spec["instruction"], max_steps=900)
    for _ in ep.run():
        pass
    assert ep.result["success"], ep.log
    end = {k: v[:3].copy() for k, v in env.get_object_dict().items()}
    demo = demos.load_demo(ep.save(tmp_path / "e.h5"))
    for _ in demos.play(env, demo, "exact"):
        pass
    assert all(np.allclose(env.get_object_dict()[k][:3], p, atol=1e-4) for k, p in end.items())
    assert demos.composite(env, "done", 640).shape[1] == 640


def test_g05_gets_droid_shaped_input():
    if not built("franka"):
        pytest.skip("franka is not built")
    sys.path.insert(0, str(Path(__file__).parents[1] / "xmem"))
    from policy_client import G05Policy
    env = LabEnv("cube_bowl", quality="fast", robot="franka")
    obs = G05Policy("ws://unused", env.embodiment).observation(env, "x")
    assert {k: v.shape for k, v in obs["images"].items()}["dummy_wrist_right"] == (3, 224, 224)
    assert set(obs["state"]) == {"right_arm", "right_gripper"} and obs["state"]["right_arm"].shape == (7,)
    assert -1e-6 <= obs["state"]["right_gripper"][0] <= 1 and obs["embodiment_type"] == "Droid_Franka"


def test_g05_gets_yam_shaped_input_and_two_actions_per_step():
    if not built("yam"):
        pytest.skip("yam is not built")
    sys.path.insert(0, str(Path(__file__).parents[1] / "xmem"))
    from policy_client import G05Policy, packb, unpackb
    env = LabEnv("cube_bowl", quality="fast", robot="yam")
    policy = G05Policy("ws://unused", env.embodiment)
    sent = []

    class Server:
        def send(self, message):
            sent.append(unpackb(message))

        def recv(self):
            if "__reset__" in sent[-1]:
                return packb({"__reset__": True})
            k = sum("__reset__" not in m for m in sent)
            return packb(dict(action=dict(left_arm=np.full(6, 0.1 * k), left_gripper=np.array([0.5])), need_obs=False))

    policy.ws = Server()
    policy.reset(env)
    action, obs, _ = policy.act(env, "x")
    assert obs["frequency"] == 30 and set(obs["images"]) == {"head_rgb", "left_wrist_rgb", "right_wrist_rgb"}
    assert all(obs["state"][f"{s}_gripper"][0] > 0.95 for s in ("left", "right"))  # YAM recordings start with open grippers
    assert np.allclose(action[:6], 0.2) and np.isclose(action[6], 0.5 * env.max_open[0])
    assert np.allclose(action[7:], env.hold_action[7:])  # what G0.5 leaves out stays as it was
    now = env.robot.get_qpos()[env.left_gripper_joint_indices[0]]
    env.pinched = lambda side: True  # holding something: squeeze, unless G0.5 wants to open
    policy._follow(env, dict(left_gripper=np.array([now / env.max_open[0]])))
    assert np.isclose(policy.command["left_gripper"][0], now - 0.008, atol=1e-6)
    env.robot.get_qpos = lambda: np.zeros(len(env.init_qpos))
    policy._follow(env, dict(left_gripper=np.array([0.5])))
    assert np.isclose(policy.command["left_gripper"][0], 0.5 * env.max_open[0])


@pytest.mark.parametrize("robot", ["yam", "widowx", "ur5", "galbot", "agibot", "tienkung"])
def test_g05_told_to_stay_put_keeps_the_robot_still(robot):
    """The state sent to G0.5, sent back as its action, must be the pose the robot is in: same units, signs and gripper range."""
    if not built(robot):
        pytest.skip(f"{robot} is not built")
    sys.path.insert(0, str(Path(__file__).parents[1] / "xmem"))
    from policy_client import G05Policy, HandPose
    env = LabEnv("cube_bowl", quality="fast", robot=robot)
    policy = G05Policy("ws://unused", env.embodiment)
    policy.command, policy.hand = {}, HandPose(env) if robot == "widowx" else None
    qpos = env.robot.get_qpos()
    for side in policy.layout["sides"]:
        policy.command[f"{side}_arm"] = qpos[getattr(env, f"{side}_arm_joint_indices")].copy()
        policy.command[f"{side}_gripper"] = np.zeros(1)
    state = policy.observation(env, "x")["state"]
    low = policy.layout.get("closed", 0.0)
    for side in policy.layout["sides"]:
        assert min(low, policy.layout["open"]) - 0.02 <= state[f"{side}_gripper"][0] <= max(low, policy.layout["open"]) + 0.02
    policy._follow(env, {k: v.copy() for k, v in state.items()})
    for side in policy.layout["sides"]:
        assert np.allclose(policy.command[f"{side}_arm"], qpos[getattr(env, f"{side}_arm_joint_indices")], atol=0.01)
        assert np.isclose(policy.command[f"{side}_gripper"][0], qpos[getattr(env, f"{side}_gripper_joint_indices")[0]], atol=1e-3)


def test_bad_stand_and_view_are_refused():
    for bad, match in ((dict(robot="franka", stand=dict(x=0)), "stand"), (dict(robot="tienkung", stand=dict(yaw=1)), "stand"), (dict(view=[1, 2, 3]), "view")):
        with pytest.raises(ValueError, match=match):
            validate(bad)
    assert set(BUILDERS) < set(SPECS)
