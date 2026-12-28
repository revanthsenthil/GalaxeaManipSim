"""Small skills for every lab robot, and how to chain them into long tasks.

An atomic skill is one motion with a start condition and a result. `needs` and `gives` say what must hold before and what
holds after in symbols, so a plan can be checked before anything moves. `ok` checks the result in the physics: a grasp
counts only if both fingers touch the object. A composite skill is a rule that turns the current state into smaller
skills. It is worked out again on every retry, so a retry goes on from wherever the last try left things.

xmem/SKILLS.md explains the method and has the measured success rates.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import transforms3d as t3d
import yaml

from .env import CONTROL_HZ
from .episode import Episode
from .skills import DROP_GAP, PASS_OVER, TWO_HANDS, LabPlanner, ScriptedPolicy, sk

TASKS_DIR = Path(__file__).parent / "tasks"
TOUCH_TILTS = (0, 20, 35, 50, 65)  # deg from fingers down, for taps and pushes
UP = np.array([0.0, 0.0, 1.0])


class SkillFailed(Exception):
    pass


class PlanError(ValueError):
    """A plan that cannot work, found before the robot moves."""


# ---- the robot's side: motions, and what the hands hold ----
class Hands(ScriptedPolicy):
    """The scripted planner's motions, cut where one skill ends and the next begins."""
    name = "skills"

    def __init__(self, seed=0):
        super().__init__(seed)
        self.took, self.over, self.until, self.look_ahead, self.touched = None, None, None, False, False

    def start(self, env):
        if self.planner is None and hasattr(env.robot, "grippers"):
            self.planner = LabPlanner(env)
        env.target, self.goal, self.tries = 0, None, 0
        self.folds, self.there, self.dropping, self.ride = [], None, None, False
        sk.ScriptedPolicy.reset(self, env)

    def play(self, env, motions):
        """The actions of a skill's motions, one at a time."""
        self.queue, self.stages, self.last, self.waited, self.until = [], motions, None, 0, None
        while True:
            if self.until and self.until():
                self.queue, self.last, self.until = [], None, None
            if (action := self.act(env)) is None:
                return
            yield action

    # what is where
    @staticmethod
    def holding(env):
        """side -> the object in that hand."""
        return {s: it for s in env.arm_sides if (it := env.held_by(s)) is not None and it["kind"] == "object"}

    def holders(self, env, obj):
        return [s for s, it in self.holding(env).items() if it is obj]

    def hand(self, env, side):
        return getattr(env.robot, f"{side}_ee_link").entity_pose

    def can(self, env, what):
        """Whether this robot has what a skill asks for: "two arms", "moving body"."""
        if what == "moving body":
            return env.body is not None
        if what == "two arms":  # with fingers along the hand's x axis, which the two-handed motions rely on
            return len(env.arm_sides) == 2 and self._local_approach(env, "left")[0] > 0.95
        raise KeyError(what)

    def two_handed(self, env, obj):
        return max(obj["size"][:2]) >= TWO_HANDS and self.can(env, "two arms")

    def aim(self, env, obj, dest=None):
        env.target = next(i for i, it in enumerate(env.objects) if it is obj)
        self.goal = dest or dict(object=obj["key"], dest=None, slot=None)
        self.look_ahead = dest is not None

    def _set_obstacles(self, env):
        """What the other hand holds is not an obstacle: it already touches the robot."""
        self._without(env, list(self.holding(env).values()), super()._set_obstacles)

    def _drop_pose(self, env, side, obj, q, hand):
        if self.stage == "grasp IK" and not self.look_ahead:  # no destination known yet: any grasp that can lift will do
            if hasattr(env.robot, "grippers"):
                a = t3d.quaternions.quat2mat(q)[:, 0]
                self.folds = self._folds(env, side, [(hand - a * sk.PRE_GRASP, q), (hand, q), (hand + UP * sk.LIFT, q)], free=(1, 2))
                if not self.folds:
                    return None
            return hand, q
        return super()._drop_pose(env, side, obj, q, hand)

    def _need(self, path, why):
        if path is None:
            raise SkillFailed(why)
        return path

    def _grip(self, env, how, sides, steps=sk.GRIP_STEPS):
        return self._solve(env, f"{how}_gripper", steps=steps, action_mode="both" if len(sides) == 2 else sides[0])

    # ---- atomic motions. Each yields paths, and raises SkillFailed if there is none ----
    def home(self, env):
        """Empty arms go back to the start pose. An arm that holds something stays."""
        free = [s for s in env.arm_sides if s not in self.holding(env)]
        now, rest = env.robot.get_qpos(), np.asarray(env.init_qpos, float)
        joints = {s: getattr(env, f"{s}_arm_joint_indices") for s in free}
        far = [s for s in free if np.abs(now[joints[s]] - rest[joints[s]]).max() > 0.05]
        if not far:
            return
        if hasattr(env.robot, "grippers"):
            self._set_obstacles(env)
            loose, backed = not self.holders(env, env.objects[env.target]), False
            while far:
                path = None
                for solid, up in ((loose, 0), (False, 0), (False, 0.08), (False, -0.04)):  # not around the target if the hand is still at it
                    self._target_obstacle(solid)
                    for side in far:  # whichever arm can go: one may stand where the other rests
                        if up and (step := self._both(env, {side: (self.hand(env, side).p + UP * up, self.hand(env, side).q)}, 12)) is not None:
                            yield step
                        if (path := self._way_home(env, side, joints[side], rest)) is not None:
                            break
                    if path is not None:
                        break
                else:
                    if env.body is not None and not backed:  # the arms may have no room right at a table or stool
                        backed = True
                        if (pose := self._room(env, far, joints, rest)) is not None:
                            yield self._drive(env, pose)
                            self._set_obstacles(env)
                            continue
                    for side in far:
                        path = self._straight_home(env, [side], joints, rest)
                        if self._is_clear(env, side, path):
                            break
                    else:
                        raise SkillFailed("no clear way back")
                far = [s for s in far if s != side]
                yield path
        else:
            yield self._straight_home(env, far, joints, rest)

    def _room(self, env, sides, joints, rest):
        """The nearest place for the body, facing the same way, where these arms can rest without touching anything."""
        pose = env.body_pose
        for step in (0.2, 0.35, 0.5):
            for turn in np.deg2rad([180, 135, -135, 90, -90]):
                there = pose | dict(x=pose["x"] + step * np.cos(pose["yaw"] + turn), y=pose["y"] + step * np.sin(pose["yaw"] + turn))
                try:
                    body = env.body_joints(**there)
                except ValueError:  # this body cannot go there
                    continue
                for side in sides:
                    arm = self._arm(side)
                    arm.robot.set_qpos(self._planner_qpos(env, body, side, rest[joints[side]]), True)
                    if arm.check_for_self_collision() or arm.check_for_env_collision():
                        break
                else:
                    return there
        return None

    def _way_home(self, env, side, joints, rest):
        now, arm = env.robot.get_qpos(), self._arm(side)
        goal = now.copy()
        goal[joints] = rest[joints]
        a, b = (np.clip(self.planner.sim2mplib_mapping(q), arm.joint_limits[:, 0], arm.joint_limits[:, 1]) for q in (now, goal))
        r = arm.plan_qpos([b], a, time_step=self.planner.time_step)
        return self.planner.get_move_trajectory(env.hold_action, **{f"{side}_result": r}) if r["status"] == "Success" else None

    def _is_clear(self, env, side, path):
        """Whether an arm touches nothing along a path."""
        q, arm, n_left = env.robot.get_qpos().copy(), self._arm(side), len(env.left_arm_joint_indices)
        for action in path[::2]:
            q[getattr(env, f"{side}_arm_joint_indices")] = action[slice(0, n_left) if side == "left" else slice(n_left + 1, len(action) - 1)]
            arm.robot.set_qpos(self.planner.sim2mplib_mapping(q), True)
            if arm.check_for_self_collision() or arm.check_for_env_collision():
                return False
        return True

    def _straight_home(self, env, sides, joints, rest):
        base, n_left, now = env.hold_action, len(env.left_arm_joint_indices), env.robot.get_qpos()
        n = int(np.ceil(max(np.abs(rest[joints[s]] - now[joints[s]]).max() for s in sides) * env.control_freq / sk.HOME_SPEED))
        out = []
        for t in np.linspace(0, 1, max(n, 2))[1:]:
            action = base.copy()
            for s in sides:
                action[slice(0, n_left) if s == "left" else slice(n_left + 1, -1)] = now[joints[s]] + t * (rest[joints[s]] - now[joints[s]])
            out.append(action)
        return out

    def go_to(self, env, obj, dest=None, again=0):
        """Move the body to where obj can be reached, or, with obj in hand, to where it can be put at dest."""
        if dest is None:
            at = env._box_frame(obj).p
            stands = list(self._stands(env, at, "left" if at[1] > 0 else "right"))
            stand = stands[again % len(stands)] if again else self._stand(env, at)
            if self._same_stand(env.body_pose, stand):
                return
            if np.linalg.norm(at[:2] - [env.body.home["x"], env.body.home["y"]]) > 1.6:
                raise SkillFailed("too far away")
            self.aim(env, obj)
            yield from self.home(env)
            yield self._drive(env, stand)
            return
        self.aim(env, obj, dest)
        d = env.destination(dest)
        point = d["frame"].p + UP * d["size"][2] / 2
        if self._same_stand(env.body_pose, self._stand(env, point)):
            return
        self._set_obstacles(env)
        self._target_obstacle(False)
        yield self._need(self._carry_to(env, point, self.holders(env, obj)[0], obj), "no way to stand and reach there")

    def reach(self, env, obj, dest=None, end=False):
        """Bring an empty, open hand to just before a grasp. dest: choose a grasp that can also put it there. end: take a long
        object by its near end, so that the other hand can take it over."""
        free = [s for s in env.arm_sides if s not in self.holding(env)]
        if not free:
            raise SkillFailed("no free hand")
        self.aim(env, obj, dest)
        self._set_obstacles(env)
        self._target_obstacle(False)
        self.stage, self.folds, self.there, self.dropping, self.over = "grasp IK", [], None, None, None
        if self.two_handed(env, obj):
            half = max(obj["size"][:2]) / 2 - 0.09
            hands = self._need(self._hands_on(env, obj, dict(left=half, right=-half)), "no grasp for both hands")
            yield self._grip(env, "open", ["left", "right"])
            pre = {f"{s}_pose": np.concatenate([p + UP * sk.PRE_GRASP, q]) for s, (p, q) in hands.items()}
            yield self._need(self._solve(env, "move_to_pose", **pre), "no way to the object")
        elif end:
            near = "left" if env._box_frame(obj).p[1] > 0 else "right"
            how = self._need(self._plan_pass(env, obj, near), "no grasp from which the other hand can take over")
            hands, self.folds = {near: (how["p"], how["q"])}, how["folds"]
            yield self._grip(env, "open", ["left", "right"])
            self.stage = "pre-grasp"
            yield self._need(self._move(env, near, how["p"] + UP * sk.PRE_GRASP, how["q"]), "no way to the object")
            self.how = how
        else:
            at = env._box_frame(obj).p
            self.ride = env.body is not None and dest is not None and not self._same_stand(self._stand(env, at), self._stand(env, env.destination(dest)["frame"].p))
            grasps = [g for g in self._grasps(env, obj) if g[0] in free]
            if not grasps:
                raise SkillFailed("too wide for the fingers")
            for side, g, q, a in grasps:
                pre = g - a * sk.PRE_GRASP
                self._target_obstacle(False)
                if not (self._ik_ok(env, side, g, q) and self._ik_ok(env, side, g + UP * sk.LIFT, q)):
                    continue
                self._target_obstacle(True)
                if self._ik_ok(env, side, pre, q) and self._drop_pose(env, side, obj, q, g) is not None:
                    break
            else:
                raise SkillFailed("no grasp within reach" + (" that can also put it there" if dest else ""))
            hands = {side: (g, q)}
            yield self._grip(env, "open", [side])
            self.stage = "pre-grasp"
            yield self._need(self._move(env, side, pre, q), "no way to the object")
        self.took = dict(obj=obj["key"], hands=hands)

    def grasp(self, env, obj):
        """Straight in, and close."""
        hands = self.took["hands"]
        self.aim(env, obj, self.goal if self.goal and self.goal["object"] == obj["key"] and self.look_ahead else None)
        self._target_obstacle(False)
        if len(hands) == 2:
            yield self._need(self._both(env, hands, 20), "no straight way in")
        else:
            (side, (p, q)), = hands.items()
            yield self._need(self._line(env, side, p, q), "no straight way in")
        yield self._grip(env, "close", list(hands))

    def _shift(self, env, sides, by, steps):
        """Move these hands, and what they hold, straight by a vector."""
        if len(sides) == 1:
            hand = self.hand(env, sides[0])
            path = self._line(env, sides[0], hand.p + by, hand.q)
            if path is not None:
                return path
        return self._both(env, {s: (self.hand(env, s).p + by, self.hand(env, s).q) for s in sides}, steps)

    def lift(self, env, obj):
        sides = self.holders(env, obj)
        self.aim(env, obj, self.goal if self.look_ahead else None)
        self._target_obstacle(False)
        for height in ((0.18, 0.12) if len(sides) == 2 else (0.14, sk.LIFT) if self.two_reach(env, obj) else (sk.LIFT, 0.06)):
            if (path := self._shift(env, sides, UP * height, 24)) is not None:
                yield path
                return
        raise SkillFailed("no way up")

    def two_reach(self, env, obj):
        return len(env.arm_sides) == 2 and max(obj["size"][:2]) >= PASS_OVER

    def turn(self, env, obj, degrees):
        """Turn what is held about the vertical, in place."""
        sides, spin = self.holders(env, obj), sk._qz(np.deg2rad(degrees))
        center, rot = env._box_frame(obj).p, t3d.quaternions.quat2mat(spin)
        goals = {s: (center + rot @ (self.hand(env, s).p - center), t3d.quaternions.qmult(spin, self.hand(env, s).q)) for s in sides}
        yield self._need(self._both(env, goals, max(15, int(abs(degrees) / 3))), "the wrist cannot turn that far")

    def move_over(self, env, obj, dest):
        """Carry it to just above its destination, around everything else."""
        sides, d = self.holders(env, obj), env.destination(dest)
        self.aim(env, obj, dest)
        self._set_obstacles(env)
        self._target_obstacle(False)
        top = d["frame"].p + UP * d["size"][2] / 2
        if len(sides) == 2:
            shift = top + UP * (obj["size"][2] / 2 + DROP_GAP) - env._box_frame(obj).p
            yield self._need(self._shift(env, sides, shift * [1, 1, 0], 40), "no way there with both hands")
            self.over = dict(obj=obj["key"], dest=dest, down=min(0.0, shift[2]))
            return
        side, self.stage = sides[0], "carry IK"
        hand = self.hand(env, side)
        path, drop = None, self._drop_pose(env, side, obj, hand.q, hand.p)
        if drop is not None:
            above, q = drop
            self.stage = "carry"
            path = self._move(env, side, above, q)
        if path is None and hasattr(env.robot, "grippers"):  # no planned way: straight across, turning it if that helps
            held, middle = hand.p - env._box_frame(obj).p, top + UP * (obj["size"][2] / 2 + DROP_GAP)
            for turn in (0, 20, -20, 40, -40, 65, -65, 90, -90):
                spin = sk._qz(np.deg2rad(turn))
                above, q = middle + t3d.quaternions.quat2mat(spin) @ held + UP * (sk.CLEAR - sk.RELEASE), t3d.quaternions.qmult(spin, hand.q)
                path = self._both(env, {side: (above, q)}, 45)
                if path is not None and self._ik_ok(env, side, above - UP * (sk.CLEAR - sk.RELEASE), q):
                    break
                path = None
        yield self._need(path, "no way to carry it there")
        self.over = dict(obj=obj["key"], dest=dest, above=above, q=q)

    def lower(self, env, obj, dest):
        sides = self.holders(env, obj)
        if len(sides) == 2:
            yield self._need(self._shift(env, sides, UP * self.over["down"], 24), "no way down")
            return
        yield self._need(self._line(env, sides[0], self.over["above"] - UP * (sk.CLEAR - sk.RELEASE), self.over["q"]), "no way down")

    def set_down(self, env, obj):
        """Put it down right below, on whatever is there."""
        sides, frame = self.holders(env, obj), env._box_frame(obj)
        below = [env.table_top_z] if self._over_table(env, frame.p) else [0.0]
        for it in env.items:
            f = env._box_frame(it)
            if it is not obj and not env.is_hidden(it) and f.p[2] < frame.p[2] and np.linalg.norm(f.p[:2] - frame.p[:2]) < (max(it["size"][:2]) + max(obj["size"][:2])) / 2:
                below.append(f.p[2] + it["size"][2] / 2)
        gap = frame.p[2] - obj["size"][2] / 2 - max(below) - DROP_GAP
        self._target_obstacle(False)
        yield self._need(self._shift(env, sides, -UP * gap, 20), "no way down")

    @staticmethod
    def _over_table(env, p):
        c = env.tabletop_center_in_world
        return abs(p[0] - c[0]) < env.table_width / 2 and abs(p[1] - c[1]) < env.table_length / 2

    def release(self, env, obj):
        """Open, and wait for the object to come to rest."""
        yield self._grip(env, "open", self.holders(env, obj))
        yield [env.hold_action] * 6

    def retreat(self, env, obj):
        """Take the open hands away without touching the object."""
        for side in self.beside(env, obj):
            hand, rot = self.hand(env, side), t3d.quaternions.quat2mat(self.hand(env, side).q)
            back = -rot @ self._local_approach(env, side)
            out = np.cross(back, rot[:, 1])  # sideways, out from between the fingers
            path = self._line(env, side, hand.p + UP * 0.11, hand.q)
            for away in (back * 0.10, UP * 0.10, back * 0.06, UP * 0.05, out * 0.09, -out * 0.09):
                path = path if path is not None else self._both(env, {side: (hand.p + away, hand.q)}, 15)
            if path is None and env.body is not None:  # the arm is at its limit: stand up a little instead
                pose = env.body_pose | dict(height=env.body_pose["height"] + 0.08)
                try:
                    env.body_joints(**pose)
                    path = self._drive(env, pose)
                except ValueError:
                    pass
            yield self._need(path, "the hand cannot get away")
        yield [env.hold_action] * 6

    def beside(self, env, obj):
        """The hands that are still right at the object without holding it."""
        near = max(obj["size"]) / 2 + 0.08
        return [s for s in env.arm_sides if s not in self.holders(env, obj) and np.linalg.norm(self.hand(env, s).p - env._box_frame(obj).p) < near]

    def reaches(self, env, side, obj, spot):
        """Whether some grasp of this object, standing at this spot of the table, is within the hand's reach."""
        at = np.array([*spot, env.table_top_z + obj["size"][2] / 2])
        for q0 in env._grasp_quats(side):
            for turn in np.deg2rad([0, 45, -45, 90]):
                q = t3d.quaternions.qmult(sk._qz(turn), q0)
                a = t3d.quaternions.quat2mat(q) @ self._local_approach(env, side)
                if self._ik_ok(env, side, at - a * sk.PAD + UP * 0.01, q) and self._ik_ok(env, side, at - a * sk.PAD + UP * sk.LIFT, q):
                    return True
        return False

    def hand_over(self, env, obj):
        """The other hand takes it, in the air, and the first lets go."""
        self.aim(env, obj, self.goal if self.look_ahead else None)
        self._target_obstacle(False)
        yield from self._hand_across(env, obj, self.how)
        if self.stage != "handed over":
            raise SkillFailed(f"stopped at: {self.stage}")

    def _touch_poses(self, env, obj, angles):
        """Hand orientations for a closed hand from above, one per angle and tilt."""
        near = "left" if env._box_frame(obj).p[1] > 0 else "right"
        for side in sorted((s for s in env.arm_sides if s not in self.holding(env)), key=lambda s: s != near):
            for q0 in env._grasp_quats(side, TOUCH_TILTS):
                for angle in angles:
                    q = t3d.quaternions.qmult(sk._qz(angle), q0)
                    yield side, q, t3d.quaternions.quat2mat(q) @ self._local_approach(env, side)

    def _touch(self, env, obj, poses, free):
        """Go to the first pose, straight through the others. Yields the side first, then a path, then the next points."""
        self.folds, self.there, started, tries = [], None, set(), 0
        for side, q, points in poses:
            self._target_obstacle(True)
            if not self._ik_ok(env, side, points[0], q):
                continue
            self._target_obstacle(False)
            if not all(self._ik_ok(env, side, p, q) for p in points[1:]):
                continue
            self._target_obstacle(True)
            if hasattr(env.robot, "grippers"):
                self.folds = self._folds(env, side, [(p, q) for p in points], free=free)
                if not self.folds:
                    continue
            self.stage = "pre-touch"
            if side not in started:
                yield side, None
                started.add(side)
            if (path := self._move(env, side, points[0], q)) is None:
                if (tries := tries + 1) == 6:
                    raise SkillFailed("no way to the object")
                continue
            yield side, path
            self._target_obstacle(False)
            for p in points[1:]:
                yield side, (p, q)
            return
        raise SkillFailed("out of reach")

    def tap(self, env, obj):
        """Touch the top with closed fingers, and come back up."""
        self.aim(env, obj)
        self._set_obstacles(env)
        low = -0.012 if hasattr(env.robot, "grippers") else 0.012  # R1 fingers reach further past the pads
        top = env._box_frame(obj).p + UP * obj["size"][2] / 2
        poses = ((s, q, [top - a * sk.PAD + UP * 0.10, top - a * sk.PAD + UP * low]) for s, q, a in self._touch_poses(env, obj, np.deg2rad([0, 30, -30, 60, -60, 90, 120, 150])))
        self.touched = False
        for side, what in self._touch(env, obj, poses, (1,)):
            if what is None:
                yield self._grip(env, "close", [side], 10)
            elif isinstance(what, tuple):
                path = self._line(env, side, *what) or self._both(env, {side: what}, 36)
                self._need(path, "no straight way down")
                self.until = lambda: self.touched or self._feel(env, obj)
                yield path
                self.until = None
                hand = self.hand(env, side)
                yield self._need(self._shift(env, [side], UP * 0.09, 15), "no way up")
            else:
                yield what

    def _feel(self, env, obj):
        self.touched = obj["key"] in env._held()
        return self.touched

    def push(self, env, obj, spot):
        """Slide it along the table to a spot with closed fingers."""
        self.aim(env, obj)
        self._set_obstacles(env)
        frame = env._box_frame(obj)
        way = np.array([*(np.asarray(spot, float) - frame.p[:2]), 0.0])
        dist = np.linalg.norm(way)
        if dist < 0.015:
            return
        way /= dist
        half = np.abs(frame.to_transformation_matrix()[:3, :3].T @ way) @ obj["size"] / 2
        low = np.array([*frame.p[:2], frame.p[2] - obj["size"][2] / 2 + (0.030 if hasattr(env.robot, "grippers") else 0.038)])  # R1 fingers reach further past the pads
        ahead = np.arctan2(way[1], way[0])
        poses = []
        for s, q, a in self._touch_poses(env, obj, [((ahead + k * np.pi / 2 + np.pi / 2) % np.pi) - np.pi / 2 for k in (0, 1)]):
            behind = low - way * (half + 0.055) - a * sk.PAD
            poses.append((s, q, [behind + UP * sk.PRE_GRASP, behind, low + way * (dist - half - 0.012) - a * sk.PAD]))
        for side, what in self._touch(env, obj, poses, (2,)):
            if what is None:
                yield self._grip(env, "close", [side], 10)
            elif isinstance(what, tuple):
                yield self._need(self._line(env, side, *what), "no straight way along the table")
            else:
                yield what
        yield self._need(self._shift(env, [side], UP * 0.10, 15), "no way up")

    def wait(self, env, seconds):
        yield [env.hold_action] * max(1, int(round(seconds * CONTROL_HZ)))


# ---- the skills ----
@dataclass
class Skill:
    """args: names of what it takes. needs, gives: fact patterns such as "held {obj}". ok(ep, before, **args): did it work?
    say: what a language-driven policy is told. can: what the robot must have. parts: a composite's rule, (ep, **args) -> steps."""
    name: str
    args: tuple
    say: str
    ok: object
    needs: tuple = ()
    gives: tuple = ()
    can: str = ""
    parts: object = None
    retry: bool = False


def _raised(ep, before, obj, **_):
    return ep.env._box_frame(obj).p[2] - before["z"][obj["key"]]


def _held(ep, before, obj, **_):
    return bool(ep.hands.holders(ep.env, obj))


def _at(ep, before, obj, dest, **_):
    return ep.env.goal_met(dest)


def _above(ep, obj, dest):
    d = ep.env.destination(dest)
    off = (d["frame"].inv() * ep.env._box_frame(obj)).p[:2]
    return bool((np.abs(off) < d["size"][:2] / 2).all())


def _turned(ep, before, obj, degrees):
    angle = lambda m: np.arctan2(m[1, 0], m[0, 0])  # noqa: E731
    now = angle(ep.env._box_frame(obj).to_transformation_matrix()) - before["yaw"][obj["key"]]
    return _held(ep, before, obj) and abs((now - np.deg2rad(degrees) + np.pi) % (2 * np.pi) - np.pi) < np.deg2rad(12)


def _near(ep, before, obj, spot):
    return np.linalg.norm(ep.env._box_frame(obj).p[:2] - spot) < 0.035


def _arrived(ep, before, **_):
    env = ep.env
    return np.abs(env.robot.get_qpos()[env.torso_joint_indices] - env.body_cmd).max() < 0.08


def _rested(ep, before):
    env = ep.env
    free = [s for s in env.arm_sides if s not in ep.hands.holding(env)]
    return all(np.abs(env.robot.get_qpos()[i] - np.asarray(env.init_qpos)[i]).max() < 0.1 for s in free for i in [getattr(env, f"{s}_arm_joint_indices")])


def _ready(ep, before, obj, **_):
    took = ep.hands.took
    return all(np.linalg.norm(ep.hands.hand(ep.env, s).p - p) < sk.PRE_GRASP + 0.03 for s, (p, _) in took["hands"].items())


ATOMIC = [
    Skill("home", (), "move the arms back to the start", _rested),
    Skill("go_to", ("obj", "dest?"), "go to the {obj}", _arrived, can="moving body"),
    Skill("reach", ("obj", "dest?", "end?"), "reach for the {obj}", _ready, needs=("free hand", "loose {obj}"), gives=("+aimed {obj}",)),
    Skill("grasp", ("obj",), "grasp the {obj}", _held, needs=("aimed {obj}",), gives=("-aimed {obj}", "+held {obj}")),
    Skill("lift", ("obj",), "lift the {obj}", lambda ep, b, obj: _held(ep, b, obj) and _raised(ep, b, obj) > 0.04, needs=("held {obj}",)),
    Skill("turn", ("obj", "degrees"), "turn the {obj} by {degrees} degrees", _turned, needs=("held {obj}",)),
    Skill("hand_over", ("obj",), "pass the {obj} to the other hand", lambda ep, b, obj: _held(ep, b, obj) and ep.hands.holders(ep.env, obj) != b["sides"][obj["key"]],
          needs=("held {obj}", "other hand free"), can="two arms"),
    Skill("move_over", ("obj", "dest"), "carry the {obj} to put it {dest}", lambda ep, b, obj, dest: _held(ep, b, obj) and _above(ep, obj, dest),
          needs=("held {obj}",), gives=("+over {obj}",)),
    Skill("lower", ("obj", "dest"), "lower the {obj}", lambda ep, b, obj, dest: _held(ep, b, obj) and _above(ep, obj, dest), needs=("held {obj}", "over {obj}")),
    Skill("set_down", ("obj",), "set the {obj} down", _held, needs=("held {obj}",)),
    Skill("release", ("obj",), "let go of the {obj}", lambda ep, b, obj: not _held(ep, b, obj), needs=("held {obj}",), gives=("-held {obj}", "-over {obj}")),
    Skill("retreat", ("obj",), "move the hand away", lambda ep, b, obj: obj["key"] not in ep.env._held(), needs=("loose {obj}",)),
    Skill("push", ("obj", "spot"), "push the {obj} to {spot}", _near, needs=("free hand", "loose {obj}"), retry=True),
    Skill("tap", ("obj",), "tap the {obj}", lambda ep, b, obj: ep.hands.touched and ep.moved(b, obj) < 0.02, needs=("free hand", "loose {obj}"), retry=True),
    Skill("wait", ("seconds",), "wait", lambda ep, b, seconds: True),
]


def _pick(ep, obj, dest=None, end=False):
    if ep.hands.holders(ep.env, obj):
        return []
    go = [("go_to", dict(obj=obj, again=ep.tries - 1))] if ep.env.body is not None else []  # a retry stands a little differently
    return [*go, ("reach", dict(obj=obj, dest=dest, end=end)), ("grasp", dict(obj=obj)), ("lift", dict(obj=obj))]


def _place(ep, obj, dest):
    go = [("go_to", dict(obj=obj, dest=dest))] if ep.env.body is not None else []
    both = dict(obj=obj, dest=dest)
    return [*go, ("move_over", both), ("lower", both), ("release", dict(obj=obj)), ("retreat", dict(obj=obj))]


def _put(ep, obj, dest):
    """Depends on the state: go on from a held object, change hands when it belongs on the other side, and after a failure
    set it down and take it differently, or go by way of the middle of the table."""
    env, hands = ep.env, ep.hands
    if env.goal_met(dest):
        return [("retreat", dict(obj=obj))] if hands.beside(env, obj) else []
    if dest.get("anywhere") and ep.last_failure:  # that place did not work: another one
        dest["spot"] = ep.free_spot(obj, choice=ep.tries - 1)
    last, target = ep.last_failure, env.destination(dest)["frame"].p
    if hands.holders(env, obj):
        if last and last[0] in ("move_over", "go_to", "lower") and "no way" in last[1]:
            return [("set_down", dict(obj=obj)), ("release", dict(obj=obj)), ("retreat", dict(obj=obj)), ("home", {}), ("put", dict(obj=obj, dest=dest))]
        return [("place", dict(obj=obj, dest=dest))]
    at, length = env._box_frame(obj).p, max(obj["size"][:2])
    across = at[1] * target[1] < 0 and min(abs(at[1]), abs(target[1])) > 0.15 and hands.can(env, "two arms")
    stuck = last and last[0] == "reach" and ("also" in last[1] or "take over" in last[1])
    if across and PASS_OVER <= length < TWO_HANDS and not stuck:
        return [("home", {}), ("pick", dict(obj=obj, end=True)), ("hand_over", dict(obj=obj)), ("home", {}), ("place", dict(obj=obj, dest=dest))]
    near = env.body is None or hands._same_stand(hands._stand(env, at), hands._stand(env, target))
    if len(env.arm_sides) == 2 and near and stuck and not dest.get("relay"):
        spot = ep.free_spot(obj, middle=True, choice=ep.tries - 2)  # one hand brings it to the middle, the other takes it from there
        relay = dict(object=obj["key"], dest=None, slot=None, spot=spot, relay=True)
        return [("home", {}), ("put", dict(obj=obj, dest=relay)), ("home", {}), ("put", dict(obj=obj, dest=dest | dict(relay=True)))]
    return [("home", {}), ("pick", dict(obj=obj, dest=dest)), ("place", dict(obj=obj, dest=dest))]


def _swap(ep, obj, other):
    a, b = ep.where_is(obj), ep.where_is(other)
    aside = dict(object=obj["key"], dest=None, slot=None, spot=ep.free_spot(obj), anywhere=True)
    return [("put", dict(obj=obj, dest=aside)), ("put", dict(obj=other, dest=a | dict(object=other["key"]))),
            ("put", dict(obj=obj, dest=b | dict(object=obj["key"])))]


def _stack(ep, objs):
    return [("put", dict(obj=o, dest=dict(object=o["key"], dest=under["key"], slot=None))) for under, o in zip(objs, objs[1:])]


COMPOSITE = [
    Skill("pick", ("obj", "dest?", "end?"), "pick up the {obj}", _held, needs=("free hand",), gives=("+held {obj}",), parts=_pick, retry=True),
    Skill("place", ("obj", "dest"), "place the {obj} {dest}", _at, needs=("held {obj}",), gives=("-held {obj}",), parts=_place),
    Skill("put", ("obj", "dest"), "put the {obj} {dest}", _at, parts=_put, retry=True, gives=("-held {obj}",)),
    Skill("put_back", ("obj",), "put the {obj} back where it was", lambda ep, b, obj: ep.env.goal_met(ep.first_place[obj["key"]]),
          parts=lambda ep, obj: [("put", dict(obj=obj, dest=ep.first_place[obj["key"]]))]),
    Skill("swap", ("obj", "other"), "swap the {obj} and the {other}", lambda ep, b, obj, other: True, parts=_swap),
    Skill("stack", ("objs",), "stack them: {objs}", lambda ep, b, objs: True, parts=_stack),
    Skill("repeat", ("times", "steps"), "do this {times} times", lambda ep, b, times, steps: True, parts=lambda ep, times, steps: steps * times),
]
SKILLS = {s.name: s for s in (*ATOMIC, *COMPOSITE)}


# ---- plans ----
def load_task(name, robot=None):
    """A task file: name, scene (a scene's name, or its text), say (the whole task in a sentence), steps, and perhaps
    robots: the ones it suits."""
    path = Path(name) if str(name).endswith((".yaml", ".yml")) else TASKS_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no task '{name}'. Available: {', '.join(list_tasks())}, or a .yaml path")
    task = yaml.safe_load(path.read_text())
    if missing := {"name", "scene", "steps"} - set(task):
        raise PlanError(f"{path.name} lacks: {', '.join(sorted(missing))}")
    if robot and robot not in task.get("robots", [robot]):
        raise PlanError(f"{task['name']} is not for the {robot}. It suits: {', '.join(task['robots'])}")
    return task


def list_tasks():
    return sorted(p.stem for p in TASKS_DIR.glob("*.yaml"))


class Plan:
    """The steps of a task, tied to the objects of a scene. Names that are not there are errors, never guesses."""

    def __init__(self, env, steps):
        self.env = env
        self.steps = [self._step(s) for s in steps]

    def _item(self, name):
        try:
            return self.env.find(name)
        except KeyError as e:
            raise PlanError(e.args[0]) from None

    def _where(self, obj, where):
        """A destination: [x, y] on the table, "slot A" or "slot A of the tray", or an object, surface or container by name."""
        base = dict(object=obj["key"], dest=None, slot=None)
        if isinstance(where, (list, tuple)):
            return base | dict(spot=[float(v) for v in where])
        if str(where).startswith("slot "):
            slot, _, tray = where[5:].partition(" of the ")
            trays = [it for it in self.env.items if slot in it["slots"] and tray in ("", it["name"])]
            if len(trays) != 1:
                raise PlanError(f"no single tray with a '{where}'")
            return base | dict(dest=trays[0]["key"], slot=slot)
        item = self._item(where)
        if item is obj:
            raise PlanError(f"the {obj['name']} can't be put on itself")
        return base | dict(dest=item["key"])

    def _step(self, step):
        if isinstance(step, str):
            step = {step: []}
        if not isinstance(step, dict) or len(step) != 1:
            raise PlanError(f"a step is one skill and what it takes, such as 'put: [red cube, tray]', not {step}")
        (name, given), = step.items()
        if name not in SKILLS:
            raise PlanError(f"no skill '{name}'. There are: {', '.join(SKILLS)}")
        skill = SKILLS[name]
        names = [a.rstrip("?") for a in skill.args]
        if not isinstance(given, dict):
            given = [given] if not isinstance(given, list) or name == "stack" else given
            if len(given) > len(names):
                raise PlanError(f"{name} takes {', '.join(names) or 'nothing'}, not {given}")
            given = dict(zip(names, given))
        if lacks := [a for a in skill.args if not a.endswith("?") and a not in given]:
            raise PlanError(f"{name} also needs: {', '.join(lacks)}")
        if extra := set(given) - set(names):
            raise PlanError(f"{name} does not take: {', '.join(sorted(extra))}")
        args = dict(given)
        for key in ("obj", "other"):
            if key in args:
                args[key] = self._item(args[key])
                if args[key]["kind"] != "object" or args[key]["fixed"]:
                    raise PlanError(f"the {args[key]['name']} is not something to pick up")
        if "objs" in args:
            args["objs"] = [self._item(o) for o in args["objs"]]
        if "steps" in args:
            args["steps"], args["times"] = [self._step(s) for s in args["steps"]], int(args["times"])
        if args.get("dest") is not None:
            args["dest"] = self._where(args["obj"], args["dest"])
        if "spot" in args:
            args["spot"] = np.array(args["spot"], float)
        return name, args

    def check(self, hands):
        """Follow the facts through the plan without moving anything. Raises PlanError at the first step that cannot start."""
        facts, n_hands = set(), len(self.env.arm_sides)

        def walk(steps, where):
            for i, (name, args) in enumerate(steps, 1):
                skill, at = SKILLS[name], f"{where}{i} ({name})"
                if skill.can and not hands.can(self.env, skill.can):
                    raise PlanError(f"step {at}: the {self.env.spec.label} does not have {skill.can}")
                if name == "repeat":
                    for _ in range(min(args["times"], 2)):  # twice shows whether it can follow itself
                        walk(args["steps"], f"{at}, ")
                    continue
                held = {f for f in facts if f.startswith("held ")}
                obj = args["obj"]["name"] if "obj" in args else ""
                for need in skill.needs:
                    need = need.format(obj=obj)
                    met = dict([("free hand", len(held) < n_hands), ("other hand free", len(held) < 2), (f"loose {obj}", f"held {obj}" not in facts)]).get(need, need in facts)
                    if not met:
                        raise PlanError(f"step {at} needs: {need}. At that point: {', '.join(sorted(facts)) or 'nothing is held'}")
                if name in ("put", "put_back", "swap", "stack") and len(held - {f"held {obj}"}) >= n_hands:
                    raise PlanError(f"step {at} needs: free hand. At that point: {', '.join(sorted(facts))}")
                for change in skill.gives:
                    fact = change[1:].format(obj=obj)
                    facts.add(fact) if change[0] == "+" else facts.discard(fact)
        walk(self.steps, "")
        return facts


# ---- running a plan ----
class PlanEpisode(Episode):
    """Runs a plan step by step. Every skill is logged with its first and last control step, so a long episode is also a
    set of short labeled demos. drivers: skill name -> policy that does that skill instead of the planner (its act gets the
    skill's sentence), until the skill's check holds or it runs out of steps."""

    def __init__(self, env, seed, steps, say="", max_steps=600, attempts=4, drivers=None):
        self.env, self.hands, self.policy = env, Hands(seed), None
        self.policy, self.drivers = self.hands, drivers or {}
        self.max_steps, self.attempts = max_steps, attempts
        self.steps, self.log, self.fired, self.goals = [], [], set(), []
        self.hands.start(env)
        self.plan = Plan(env, steps)
        self.left_in_hand = self.plan.check(self.hands)
        self.instruction = say or "; ".join(self.sentence(n, a) for n, a in self.plan.steps)
        env.goals, env.language_instruction = [], self.instruction
        self.first_place = {it["key"]: self.where_is(it) for it in env.objects if not env.is_hidden(it)}
        self.expected, self.last_failure = {}, None
        self.reset_info, self.start = env._get_reset_info(), env._get_obs()
        self.result = dict(success=False, scored=True, goals=[], steps=0, reason="not finished")

    # what is where, for rules
    def where_is(self, obj):
        """The place an object is at now, as a destination: what it stands on or in, or else that spot of the table."""
        env, frame = self.env, self.env._box_frame(obj)
        for it in env.items:
            if it is obj or it["kind"] == "prop" or env.is_hidden(it):
                continue
            for slot in it["slots"] or [None]:
                goal = dict(object=obj["key"], dest=it["key"], slot=slot)
                if env.goal_met(goal, held=set()):
                    return goal
        return dict(object=obj["key"], dest=None, slot=None, spot=[float(v) for v in frame.p[:2]])

    def free_spot(self, obj, middle=False, choice=0):
        """A clear place on the table for this object, the nearest one, or the one nearest the middle. choice: 1 for the second
        best that is at least 5 cm away from the best, and so on."""
        env, own = self.env, np.linalg.norm(obj["size"][:2]) / 2
        others = [(env._box_frame(it).p[:2], np.linalg.norm(it["size"][:2]) / 2) for it in env.items if it is not obj and not env.is_hidden(it)]
        x0, at = env.tabletop_center_in_world[0], env._box_frame(obj).p[:2]
        near = np.array([x0 - 0.05, 0.0]) if middle else at
        spots = [np.array([x, y]) for x in np.arange(x0 - 0.14, x0 + 0.06, 0.02) for y in np.arange(-0.10 if middle else -0.30, 0.11 if middle else 0.31, 0.02)]
        clear = [s for s in spots if np.linalg.norm(s - at) > own + 0.05 and all(np.linalg.norm(s - p) > r + own + 0.045 for p, r in others)]
        if not clear:
            raise SkillFailed("no free place on the table")
        picked = []
        for s in sorted(clear, key=lambda s: np.linalg.norm(s - near)):
            if all(np.linalg.norm(s - p) >= 0.05 for p in picked):
                picked.append(s)
        self.hands.aim(env, obj)
        self.hands._set_obstacles(env)
        self.hands._target_obstacle(False)
        ok = (s for s in picked if (all if middle else any)(self.hands.reaches(env, side, obj, s) for side in env.arm_sides))
        good = [s for _, s in zip(range(choice + 1), ok)]
        if not good:
            raise SkillFailed("no free place on the table within reach")
        return [float(v) for v in good[choice % len(good)]]

    def moved(self, before, obj):
        return float(np.linalg.norm(self.env._box_frame(obj).p[:2] - before["xy"][obj["key"]]))

    def sentence(self, name, args):
        def text(key, v):
            if key == "dest" and v is not None:
                if v.get("spot") is not None:
                    return "on the table"
                it = self.env.find(v["dest"])
                return f"in slot {v['slot']}" if v["slot"] else f"{'in' if it['kind'] == 'container' else 'on'} the {it['name']}"
            if key == "objs":
                return ", ".join(o["name"] for o in v)
            return v["name"] if isinstance(v, dict) else "a spot" if key == "spot" else str(v)
        return SKILLS[name].say.format(**{k: text(k, v) for k, v in args.items() if k != "steps"})

    def _now(self):
        boxes = {it["key"]: self.env._box_frame(it) for it in self.env.items}
        rot = {k: f.to_transformation_matrix() for k, f in boxes.items()}
        return dict(z={k: f.p[2] for k, f in boxes.items()}, xy={k: f.p[:2].copy() for k, f in boxes.items()},
                    yaw={k: np.arctan2(m[1, 0], m[0, 0]) for k, m in rot.items()},
                    sides={it["key"]: self.hands.holders(self.env, it) for it in self.env.objects})

    # carrying out
    def _act(self, name, args, parents):
        """One atomic skill, or any skill that has a driver. Raises SkillFailed if it does not work."""
        env, skill, sentence, before = self.env, SKILLS[name], self.sentence(name, args), self._now()
        first, why, driver = len(self.steps), "", self.drivers.get(name)
        try:
            if driver:
                driver.reset(env, args.get("dest"))
                actions = self._driven(driver, skill, args, before, sentence)
            else:
                if skill.needs and "held" in skill.needs[0] and not self.hands.holders(env, args["obj"]):
                    raise SkillFailed("it is no longer held")
                actions = self.hands.play(env, getattr(self.hands, name)(env, **args))
            for action in actions:
                self._step(action, sentence)
                if name == "tap" and not self.hands.touched:
                    self.hands._feel(env, args["obj"])
                if len(self.steps) - first > self.max_steps:
                    raise SkillFailed("took too long")
                yield dict(step=len(self.steps), goal=self.done, prompt=sentence, attempt=self.tries)
            if not skill.ok(self, before, **args):
                lost = "held {obj}" in skill.needs and name != "release" and not self.hands.holders(env, args["obj"])
                raise SkillFailed("it slipped out of the hand" if lost else "the check afterwards failed")
        except SkillFailed as e:
            why = str(e)
        self.log.append(dict(skill=name, of=parents, prompt=sentence, first=first, step=len(self.steps), attempt=self.tries, met=not why, ended=why or "done"))
        if why:
            self.last_failure = (name, why)
            raise SkillFailed(f"{name}: {why}")

    def _driven(self, driver, skill, args, before, sentence):
        """Another policy's actions. A held object must stay up for half a second before a pick counts."""
        good = 0
        for _ in range(self.max_steps):
            good = good + 1 if skill.ok(self, before, **args) and (skill.name != "pick" or _raised(self, before, **args) > 0.04) else 0
            if good > CONTROL_HZ // 2 or (action := driver.act(self.env, sentence)) is None:
                return
            yield action

    def _do(self, name, args, parents=(), retry=True):
        skill = SKILLS[name]
        whole = skill.parts is None or name in self.drivers
        unit, first = skill.retry and retry, len(self.steps)  # what is tried again as a whole when any part of it fails
        tries = self.attempts if unit else 1
        for attempt in range(tries):
            if unit:
                self.tries, self.last_failure = attempt + 1, self.last_failure if attempt else None
            try:
                if whole:
                    yield from self._act(name, args, parents)
                else:
                    before = self._now()
                    for part, given in skill.parts(self, **args):
                        yield from self._do(part, given, (*parents, name), retry and not skill.retry)
                    if not skill.ok(self, before, **args):
                        self.last_failure = (name, "the check afterwards failed")
                        raise SkillFailed(f"{name}: the check afterwards failed")
                if name in ("put", "place"):
                    self.expected[args["obj"]["key"]] = args["dest"]
                elif name in ("grasp", "push"):
                    self.expected.pop(args["obj"]["key"], None)
                self.env.goals = list(self.expected.values())
                if unit:
                    self.log.append(dict(unit=name, prompt=self.sentence(name, args), first=first, step=len(self.steps), tries=attempt + 1, met=True))
                return
            except SkillFailed:
                if attempt == tries - 1:
                    if unit:
                        self.log.append(dict(unit=name, prompt=self.sentence(name, args), first=first, step=len(self.steps), tries=tries, met=False))
                    raise

    def run(self):
        env, self.done, self.tries, reason = self.env, 0, 1, ""
        for name, args in self.plan.steps:
            self._events(self.done)
            try:
                yield from self._do(name, args)
            except SkillFailed as e:
                reason = f"step {self.done + 1} of {len(self.plan.steps)}, '{self.sentence(name, args)}', stopped at {e}"
                break
            self.done += 1
        self._events(self.done)
        for _ in range(CONTROL_HZ):  # it has to stay done for a second
            self._step(env.hold_action, self.instruction)
            yield dict(step=len(self.steps), goal=self.done, prompt="hold", attempt=0)
        self.goals = list(self.expected.values())
        met = [env.goal_met(g) for g in self.goals]
        if not reason and not all(met):
            lost = [env.find(g["object"])["name"] for g, m in zip(self.goals, met) if not m]
            reason = f"no longer where it was put: {', '.join(lost)}"
        self.result = dict(success=not reason, scored=True, goals=met, steps=len(self.steps), reason=reason or "all steps done",
                           steps_done=self.done, steps_total=len(self.plan.steps))
