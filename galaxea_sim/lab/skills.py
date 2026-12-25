"""Policies for LabEnv. Each has reset(env, goal) and act(env, prompt) -> action, or None when it has nothing more to do."""
import sys
from pathlib import Path

import mplib
import numpy as np
import transforms3d as t3d
from mplib.collision_detection.fcl import Box
from mplib.pymp import Pose

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "xmem"))  # Kalie's planner and G0.5 client live there
import scripted_kitting as sk  # noqa: E402

DROP_GAP = 0.004  # m above a slot or another object at release
CARRY_MARGINS = (0.01, 0.0, -0.01)  # m of clearance around a carried object. Less when it starts out next to something
RIM_GAP = 0.015   # m added to the planner's 1 cm above a container's rim, so opening fingers clear the walls


class ScriptedPolicy(sk.ScriptedPolicy):
    """The kitting planner, aimed at any goal: a container, a tray slot, or the top of another object."""
    name = "scripted"
    retries = True  # a failed pick is tried again with new random choices

    def __init__(self, seed=0):
        super().__init__(seed)
        mplib.set_global_seed(int(seed))  # the motion planner draws its own random numbers

    def reset(self, env, goal):
        self.goal = goal
        env.target = next(i for i, o in enumerate(env.objects) if o["key"] == goal["object"])
        super().reset(env)

    def act(self, env, prompt=None):
        return super().act(env)[0]

    def _set_obstacles(self, env):
        hidden = [it for it in env.items if env.is_hidden(it)]
        items, env.items = env.items, [it for it in env.items if it not in hidden]
        try:
            super()._set_obstacles(env)
        finally:
            env.items = items

    def _stages(self, env):
        yield from super()._stages(env)
        if self.stage in ("carry IK", "carry"):  # no way to the goal from here: put it back instead of dropping it
            hand = getattr(env.robot, f"{self.side}_ee_link").entity_pose
            if (down := self._line(env, self.side, hand.p - [0, 0, sk.LIFT - 0.002], hand.q)) is not None:
                yield down
                yield self._solve(env, "open_gripper", steps=sk.GRIP_STEPS, action_mode=self.side)
                if (up := self._line(env, self.side, hand.p, hand.q)) is not None:
                    yield up

    def _move(self, env, side, p, q):
        """While carrying, plan with the held object attached to the hand, so it does not sweep through the scene."""
        self.side = side
        if self.stage != "carry":
            return super()._move(env, side, p, q)
        obj = env.objects[env.target]
        arm = self._arms()[0 if side == "left" else 1]
        held = getattr(env.robot, f"{side}_ee_link").entity_pose.inv() * env._box_frame(obj)
        for margin in CARRY_MARGINS:
            arm.update_attached_object(Box(np.maximum(obj["size"] + margin, 0.005)), Pose(held.p, held.q), name="held")
            try:
                traj = super()._move(env, side, p, q)
            finally:
                arm.detach_object("held", also_remove=True)
            if traj is not None:
                return traj
        return None

    def _drop_pose(self, env, side, obj, q, hand):
        d = env.destination(self.goal)
        frame = env._box_frame(obj)
        offset = t3d.quaternions.quat2mat(q).T @ (hand - (frame.p - [0, 0, obj["size"][2] / 2]))
        center, half = d["frame"].p, d["size"] / 2
        top = center[2] + half[2]
        if d["open"]:
            room = np.maximum(half[:2] - np.max(obj["size"][:2]) / 2 - 0.02, 0)
            top += RIM_GAP
        else:
            room, top = np.zeros(2), top - sk.RELEASE + DROP_GAP  # the planner releases sk.RELEASE above `top`
        rot = d["frame"].to_transformation_matrix()[:2, :2]
        inside = [] if not d["open"] else [
            (f.p[:2], np.linalg.norm(it["size"][:2]) / 2, f.p[2] + it["size"][2] / 2)
            for it in env.items if it is not obj and it["kind"] == "object" and not env.is_hidden(it)
            for f in [env._box_frame(it)] if (np.abs(rot.T @ (f.p[:2] - center[:2])) < half[:2]).all()]
        reach = np.linalg.norm(obj["size"][:2]) / 2
        for turn in self.rng.permutation(np.deg2rad([0, 15, -15, 30, -30, 45, -45, 60, -60, 90, -90])):
            q2 = t3d.quaternions.qmult(sk._qz(turn), q)
            spots = center[:2] + self.rng.uniform(-room, room, (12 if inside else 4 if room.any() else 1, 2)) @ rot.T
            if inside:  # the freest spots first, and over whatever is already there
                spots = sorted(spots, key=lambda s: -min(np.linalg.norm(s - p) - r for p, r, _ in inside))[:4]
            for spot in spots:
                over = max([top] + [t + DROP_GAP for p, r, t in inside if np.linalg.norm(spot - p) < 0.7 * (r + reach)])
                above = np.array([*spot, over + sk.CLEAR]) + t3d.quaternions.quat2mat(q2) @ offset
                if self._ik_ok(env, side, above, q2) and self._ik_ok(env, side, above - [0, 0, sk.CLEAR - sk.RELEASE], q2):
                    return above, q2
        return None


class G05Policy:
    """G0.5 through its policy server (start it with `bash xmem/up.sh --robot r1lite --server-only`)."""
    name = "g05"
    retries = False

    def __init__(self, server="ws://127.0.0.1:8765"):
        self.server, self.client = server, None

    def reset(self, env, goal=None):
        import policy_client
        if self.client is None or self.client.embodiment != env.embodiment:
            self.client = policy_client.G05Policy(self.server, env.embodiment)
        try:
            self.client.reset(env)
        except OSError as e:
            self.client = None
            raise ConnectionError(f"no G0.5 server at {self.server}. Start it with: bash xmem/up.sh --robot {env.lab_robot} --server-only") from e
        except Exception:
            self.client = None  # a dropped connection must not poison the next run
            raise

    def act(self, env, prompt):
        try:
            return self.client.act(env, prompt)[0]
        except Exception:
            self.client = None
            raise


def make_policy(name, seed=0, server="ws://127.0.0.1:8765"):
    if name == "scripted":
        return ScriptedPolicy(seed)
    if name == "g05":
        return G05Policy(server)
    raise ValueError(f"unknown policy '{name}'. Use scripted or g05")
