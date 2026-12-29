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
GO_ROUND = (0, 30, -30, 60, -60, 90, -90)  # deg the hand may turn about what it holds upright, to get somewhere
SWEPT = 0.06  # m, how close to the spot swept things must lie
OPENED, CLOSED = 0.10, 0.004  # m a drawer comes out when it is opened, and may stay out when it is closed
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
        self.took, self.over, self.until, self.look_ahead, self.touched, self.then = None, None, None, False, False, None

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
        return {s: it for s in env.arm_sides if (it := env.held_by(s)) is not None and (it["kind"] == "object" or "handle" in it)}

    def holders(self, env, obj):
        return [s for s, it in self.holding(env).items() if it["key"] == obj["key"]]  # a handle has its drawer's key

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

    def _set_obstacles(self, env, but=()):
        """What the other hand holds is not an obstacle: it already touches the robot. A knob is its own handle."""
        part = env.objects[env.target].get("of")
        but = [*but, *self.holding(env).values(), *([part] if part and part["joint"]["kind"] == "turn" else [])]
        self._without(env, but, super()._set_obstacles)

    def _drop_pose(self, env, side, obj, q, hand):
        if self.stage == "grasp IK" and not self.look_ahead:  # no destination known yet: any grasp that can lift will do
            if hasattr(env.robot, "grippers"):
                a = t3d.quaternions.quat2mat(q)[:, 0]
                after = self._afterwards(env, obj, hand, q)
                self.folds = self._folds(env, side, [(hand - a * sk.PRE_GRASP, q), (hand, q), *after], free=range(1, 2 + len(after)))
                if not self.folds:
                    return None
            return hand, q
        return super()._drop_pose(env, side, obj, q, hand)

    def _afterwards(self, env, obj, p, q):
        """Where a hand at (p, q) goes once it has grasped: up, or whatever self.then says: along a vector, or round by some degrees."""
        if not self.then or "into" in self.then:
            return [(p + UP * sk.LIFT, q)]
        if "by" in self.then:
            return [(p + self.then["by"] * t, q) for t in (0.5, 1.0)]
        middle, n, out = env._box_frame(obj).p, max(1, int(np.ceil(abs(self.then["degrees"]) / 30))), []
        for k in range(1, n + 1):
            spin = sk._qz(np.deg2rad(self.then["degrees"]) * k / n)
            out.append((middle + t3d.quaternions.quat2mat(spin) @ (p - middle), t3d.quaternions.qmult(spin, q)))
        return out

    def _gets_off(self, env, obj, side, p, q, a):
        """Whether the hand can still back out or up at the far end of the motion, where the arm may be folded to its limit."""
        end, _ = self._afterwards(env, obj, p, q)[-1]
        return self._ik_ok(env, side, end, q) and any(self._ik_ok(env, side, end + away, q) for away in (UP * 0.10, -a * 0.10))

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

    def reach(self, env, obj, dest=None, end=False, then=None):
        """Bring an empty, open hand to just before a grasp. dest: choose a grasp that can also put it there. end: take a long
        object by its near end, so that the other hand can take it over. then: choose a grasp with which the hand can also move
        by a vector, dict(by=...), or turn, dict(degrees=...), instead of up, or later go down into a container with it, dict(into=dest)."""
        free = [s for s in env.arm_sides if s not in self.holding(env)]
        if not free:
            raise SkillFailed("no free hand")
        self.aim(env, obj, dest)
        self.then = then
        if then and "by" in then and "joint" in obj.get("of", {}) and then["by"] @ self.axis(env, obj) < 0:
            self._set_obstacles(env, self._goes_along(env, obj))  # the hand will be where the open drawer and what is in it are now
        else:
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
            if then and "into" in then:
                grasps = self._can_dip(env, obj, then["into"], grasps)
            elif then and "by" in then and "of" in obj:  # first those from which the hand can also leave the handle afterwards
                gets_off = {id(g): self._gets_off(env, obj, *g) for g in grasps}
                grasps = sorted(grasps, key=lambda g: not gets_off[id(g)])
            for side, g, q, a in grasps:
                pre = g - a * sk.PRE_GRASP
                self._target_obstacle(False)
                if not (self._ik_ok(env, side, g, q) and self._ik_ok(env, side, *self._afterwards(env, obj, g, q)[-1])):
                    continue
                self._target_obstacle(True)
                if self._ik_ok(env, side, pre, q) and self._drop_pose(env, side, obj, q, g) is not None:
                    break
            else:
                raise SkillFailed("no grasp within reach" + (" that can also put it there" if dest else " that can also move it" if then else ""))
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
            path = self._line(env, side, p, q)
            if path is None and "of" in obj:  # a handle is close to what it belongs to: go in without the planner's safety margin
                path = self._both(env, hands, 20)
            yield self._need(path, "no straight way in")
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
        d = env.destination(dest)
        if obj["size"][2] > 2 * max(obj["size"][:2]) and not d["open"]:  # a tall thing that got askew in the hand would fall over
            p, q, lean = self._upright(env, sides[0], obj, d["frame"].p + UP * (d["size"][2] / 2 + DROP_GAP))
            if lean > np.deg2rad(3) and (path := self._both(env, {sides[0]: (p, q)}, 24)) is not None:
                yield path
                return
        yield self._need(self._line(env, sides[0], self.over["above"] - UP * (sk.CLEAR - sk.RELEASE), self.over["q"]), "no way down")

    def _upright(self, env, side, obj, point, turn=0):
        """The hand's pose that has the lower end of what it holds at this point, standing up, and how far (rad) it leans now."""
        m, hand = env._box_frame(obj).to_transformation_matrix(), self.hand(env, side)
        end, axis = m[:3, 3] - m[:3, 2] * obj["size"][2] / 2, np.cross(m[:3, 2], UP)
        lean = np.arctan2(np.linalg.norm(axis), m[2, 2])
        fix = t3d.quaternions.axangle2quat(axis / np.linalg.norm(axis), lean) if lean > 0.005 else np.array([1.0, 0, 0, 0])
        fix = t3d.quaternions.qmult(sk._qz(np.deg2rad(turn)), fix)
        return point + t3d.quaternions.quat2mat(fix) @ (hand.p - end), t3d.quaternions.qmult(fix, hand.q), lean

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
        self._set_obstacles(env, self._goes_along(env, obj) if "of" in obj else ())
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

    def _hover(self, env, obj, height, fits=lambda side, q, p: True):
        """Bring a closed, empty hand (self.side) to right above an object."""
        self.aim(env, obj)
        self._set_obstacles(env)
        top = env._box_frame(obj).p + UP * obj["size"][2] / 2
        poses = ((s, q, [top + UP * height - a * sk.PAD]) for s, q, a in self._touch_poses(env, obj, np.deg2rad([0, 45, -45, 90])))
        poses = (pose for pose in poses if fits(pose[0], pose[1], pose[2][0]))
        for side, what in self._touch(env, obj, poses, ()):
            if what is None:
                yield self._grip(env, "close", [side], 10)
            else:
                yield what
        self.side = side

    def point_at(self, env, obj):
        """Hold a closed hand right above an object for a second without touching it."""
        yield from self._hover(env, obj, 0.07)
        yield [env.hold_action] * CONTROL_HZ

    def circle(self, env, obj):
        """Draw a circle in the air above an object."""
        for size, height in ((0.045, 0.09), (0.035, 0.07), (0.035, 0.12)):
            ring = [size * np.array([np.cos(a), np.sin(a), 0]) for a in np.linspace(0, 2 * np.pi, 13)]
            fits = lambda side, q, p: all(self._ik_ok(env, side, p + r, q) for r in ring[:12:3])  # noqa: B023, E731
            try:
                yield from self._hover(env, obj, height, fits)
            except SkillFailed as e:
                if "reach" not in str(e):
                    raise
                continue
            hand = self.hand(env, self.side)
            for r in ring:
                if (path := self._both(env, {self.side: (hand.p + r, hand.q)}, 5)) is None:
                    break
                yield path
            else:
                return
        raise SkillFailed("the hand cannot follow the circle")

    def press(self, env, obj, seconds=1.0):
        """Push down on the top with closed fingers for a while, like a button, then come back up."""
        self.aim(env, obj)
        self._set_obstacles(env)
        low = -0.012 if hasattr(env.robot, "grippers") else 0.012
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
                yield [env.hold_action] * int(seconds * CONTROL_HZ)
                yield self._need(self._shift(env, [side], UP * 0.09, 15), "no way up")
            else:
                yield what

    def wave(self, env, times=2):
        """Swing an empty hand from side to side."""
        free = [s for s in env.arm_sides if s not in self.holding(env)]
        for side in free[::-1]:
            for up in (0.05, 0.0, 0.10):
                for reach in (0.07, 0.05):
                    hand = self.hand(env, side)
                    ends = [(hand.p + UP * up + [0, k * reach, 0], hand.q) for k in (1, -1)]
                    paths = self._both(env, {side: ends[0]}, 8)
                    if paths is None or not all(self._reach_line(env, side, a, b) for a, b in (ends, ends[::-1])):
                        continue
                    yield paths
                    for i in range(2 * int(times)):
                        yield self._need(self._both(env, {side: ends[(i + 1) % 2]}, 8), "the hand cannot swing there")
                    return
        raise SkillFailed("no room to wave")

    def _reach_line(self, env, side, a, b):
        return all(self._ik_ok(env, side, a[0] + t * (b[0] - a[0]), a[1]) for t in (0, 0.5, 1))

    def shake(self, env, obj, times=3):
        """Move what is held quickly back and forth, in whichever direction there is room."""
        sides = self.holders(env, obj)
        self.aim(env, obj)
        self._target_obstacle(False)
        ways = [(0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1)]
        for by in (np.array(way) * far for far in (0.07, 0.05) for way in ways):
            if (path := self._shift(env, sides, by, 6)) is None:
                continue
            yield path
            for i in range(2 * int(times) - 1):
                yield self._need(self._shift(env, sides, by * (-1 if i % 2 == 0 else 1), 6), "no room to shake")
            return
        raise SkillFailed("no room to shake")

    def tilt(self, env, obj, degrees=70):
        """Tip what is held over, as if pouring, and bring it upright again."""
        sides, center = self.holders(env, obj), env._box_frame(obj).p
        self.aim(env, obj)
        self._target_obstacle(False)
        start = {s: self.hand(env, s) for s in sides}
        way = np.array([0, -np.sign(center[1]) * 0.08, 0])  # towards the middle, where an arm has more room
        for by in (UP * 0, UP * 0.05, UP * 0.05 + way, UP * 0.10, UP * 0.08 + [-0.08, 0, 0], UP * 0.08 + way + [-0.08, 0, 0]):
            for axis in np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [1, 1, 0], [1, -1, 0], [-1, 1, 0], [-1, -1, 0]]) / 1.0:
                axis, poses = axis / np.linalg.norm(axis), []
                for t in np.linspace(0, 1, 5)[1:]:
                    spin = t3d.quaternions.axangle2quat(axis, np.deg2rad(degrees) * t)
                    rot = t3d.quaternions.quat2mat(spin)
                    poses.append({s: (center + by * t + rot @ (h.p - center), t3d.quaternions.qmult(spin, h.q)) for s, h in start.items()})
                if not all(self._ik_ok(env, s, *pose[s]) for pose in poses for s in sides):
                    continue
                if (path := self._both(env, poses[0], 8)) is None or self._both(env, poses[-1], 32) is None:
                    continue
                yield path
                for pose in [*poses[1:], *poses[:-1][::-1], {s: (h.p, h.q) for s, h in start.items()}]:
                    yield self._need(self._both(env, pose, 8), "the wrist cannot turn that far")
                return
        raise SkillFailed("the wrist cannot turn that far")

    def show(self, env, obj):
        """Raise what is held and keep it still for a second."""
        sides = self.holders(env, obj)
        self.aim(env, obj)
        self._target_obstacle(False)
        way = env.tabletop_center_in_world - env._box_frame(obj).p
        inward = np.array([-0.08, np.clip(way[1], -0.12, 0.12), 0])
        out = np.array([0, -0.10 * np.sign(way[1]), 0])
        for by in (UP * 0.12, UP * 0.08, UP * 0.10 + inward, UP * 0.05, UP * 0.05 + inward, UP * 0.08 + out, UP * 0.05 + out, UP * 0.05 + [0.06, 0, 0]):
            if (path := self._shift(env, sides, by, 18)) is not None:
                yield path
                yield [env.hold_action] * CONTROL_HZ
                return
        raise SkillFailed("no way up")

    def drag(self, env, obj, spot):
        """Slide what is held along the table without lifting it."""
        sides, at = self.holders(env, obj), env._box_frame(obj).p
        self.aim(env, obj)
        self._target_obstacle(False)
        by = np.array([*(np.asarray(spot, float) - at[:2]), 0.002])
        yield self._need(self._shift(env, sides, by, max(10, int(np.linalg.norm(by) / 0.008))), "no straight way along the table")

    def wipe(self, env, obj, dest, strokes=2):
        """Rub what is held back and forth over a surface, and raise it again."""
        sides, d = self.holders(env, obj), env.destination(dest)
        self.aim(env, obj)
        self._target_obstacle(False)
        top = d["frame"].p[2] + d["size"][2] / 2
        down = env._box_frame(obj).p[2] - obj["size"][2] / 2 - top - 0.001
        room = float(max(0.04, min(0.08, d["size"][:2].min() / 2 - max(obj["size"][:2]) / 2)))
        for by in (np.array(way) * far for far in (room, 0.04) for way in [(0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0)]):
            if (path := self._shift(env, sides, -UP * down, 20)) is None or self._shift(env, sides, by - UP * down, 20) is None:
                continue
            yield path
            for i in range(2 * int(strokes)):
                yield self._need(self._shift(env, sides, by * (1 if i % 2 == 0 else -1), 10), "no straight way over the surface")
            yield self._need(self._shift(env, sides, UP * down, 18), "no way up")
            return
        raise SkillFailed("no way down")

    def drop(self, env, obj, dest):
        """Let go from where it is held, above a container."""
        yield self._grip(env, "open", self.holders(env, obj))
        yield [env.hold_action] * 10

    # with something in hand that is not lifted: handles, knobs, spoons, pegs
    @staticmethod
    def axis(env, obj):
        """The way a drawer opens, in the world."""
        return -obj["of"]["anchor"].to_transformation_matrix()[:3, 0]

    @staticmethod
    def _goes_along(env, obj):
        """What moves together with a handle: its drawer, and what is in it."""
        return [obj["of"], *(it for it in env.items if it["kind"] == "object" and env.goal_met(dict(object=it["key"], dest=obj["key"], slot=None), held=set()))]

    def _calm_line(self, env, side, p, q):
        """A straight line, but none in which the arm swings over to another way of folding (the R1 planner's lines can)."""
        path, n_left, now = self._line(env, side, p, q), len(env.left_arm_joint_indices), env.robot.get_qpos()
        if path is None:
            return None
        arm = np.array([now[getattr(env, f"{side}_arm_joint_indices")], *(a[slice(0, n_left) if side == "left" else slice(n_left + 1, n_left + 1 + len(env.right_arm_joint_indices))] for a in path)])
        return path if np.abs(np.diff(arm, axis=0)).max() < 0.4 else None

    def pull(self, env, obj, by):
        """Move what is held straight along an axis without lifting it. by: a vector, or for a drawer how far (m) it opens."""
        sides, by = self.holders(env, obj), self.vector(env, obj, by)
        self.aim(env, obj)
        self._set_obstacles(env)
        self._target_obstacle(False)
        steps, goals = max(12, int(np.linalg.norm(by) / 0.006)), {s: (self.hand(env, s).p + by, self.hand(env, s).q) for s in sides}
        yield self._need(self._both(env, goals, steps) or (self._calm_line(env, sides[0], *goals[sides[0]]) if len(sides) == 1 else None), "no straight way for the hand")

    def vector(self, env, obj, by):
        by = np.asarray(by, float)
        return self.axis(env, obj) * by if by.ndim == 0 else np.array([*by[:2], 0.0])

    def twist(self, env, obj, degrees):
        """Turn what is held about the vertical where it stands, like a knob."""
        self.aim(env, obj)
        sides, spin = self.holders(env, obj), lambda angle: sk._qz(np.deg2rad(angle))  # noqa: E731
        center, start = env._box_frame(obj).p, {s: self.hand(env, s) for s in sides}
        turned = lambda angle: {s: (center + t3d.quaternions.quat2mat(spin(angle)) @ (h.p - center), t3d.quaternions.qmult(spin(angle), h.q)) for s, h in start.items()}  # noqa: E731
        if (path := self._both(env, turned(degrees), max(15, int(abs(degrees) / 3)))) is not None:
            yield path
        else:  # bit by bit, along the joints that the grasp was chosen for
            for angle in np.linspace(0, degrees, max(2, int(np.ceil(abs(degrees) / 5))) + 1)[1:]:
                (side, (p, q)), = turned(angle).items()
                yield self._need(self._calm_line(env, side, p, q), "the wrist cannot turn that far")
        yield [env.hold_action] * 5

    def _tips(self, env, side):
        """How high the fingertips are: 3 cm past the middle of the pads."""
        hand = self.hand(env, side)
        return (hand.p + t3d.quaternions.quat2mat(hand.q) @ self._local_approach(env, side) * (sk.PAD + 0.03))[2]

    @staticmethod
    def _dip(obj, d, tips):
        """How far below a container's rim the lower end of an object can go, if the fingertips are `tips` above that end."""
        if "opening" in (d["item"] or {}):
            return float(np.clip(tips - 0.012, 0.006, d["size"][2] - 0.010))
        return max(min(d["size"][2] - 0.018, tips - 0.004), 0.015)  # the fingers stay out if the object is long enough

    def _can_dip(self, env, obj, dest, grasps, most=8):
        """The same grasps, but first those with which the hand can also hold the object down in that container, and move it round in it."""
        d, frame, good, low_grip = env.destination(dest), env._box_frame(obj), [], []
        rim, end = d["frame"].p + UP * d["size"][2] / 2, frame.p - UP * obj["size"][2] / 2
        self._set_obstacles(env, [d["item"]])
        self._target_obstacle(False)
        round_ = [np.zeros(3)] if "opening" in d["item"] else [0.025 * np.array([np.cos(a), np.sin(a), 0]) for a in np.arange(4) * np.pi / 2]
        for grasp in grasps:
            side, g, q, a = grasp
            tips = (g + a * (sk.PAD + 0.03) - end)[2]
            low = rim - UP * self._dip(obj, d, tips)
            for turn in GO_ROUND:
                spin = sk._qz(np.deg2rad(turn))
                if all(self._ik_ok(env, side, low + r + t3d.quaternions.quat2mat(spin) @ (g - end), t3d.quaternions.qmult(spin, q)) for r in round_):
                    (good if tips > 0.022 else low_grip).append(grasp)  # with a low grip the fingers come close to the rim
                    break
            if len(good) == most:
                break
        self._set_obstacles(env)
        good += low_grip
        return [*good, *(g for g in grasps if not any(g is one for one in good))]

    def stir(self, env, obj, dest, times=2):
        """Dip what is held into a container and move it round in circles, then raise it again."""
        (side, *_), d = self.holders(env, obj), env.destination(dest)
        self.aim(env, obj)
        self._set_obstacles(env, [d["item"]])  # the fingertips go right down to its rim
        self._target_obstacle(False)
        rim = d["frame"].p[2] + d["size"][2] / 2
        frame, start = env._box_frame(obj), self.hand(env, side)
        bottom = frame.p[2] - obj["size"][2] / 2
        low = rim - self._dip(obj, d, self._tips(env, side) - bottom)
        room = float(d["size"][:2].min() / 2 - max(obj["size"][:2]) / 2 - 0.012)
        ways = ((min(s, room), t, np.array([x, 0.0]) if s + abs(x) <= room else None) for x in (0, -0.02, 0.02) for s in (0.035, 0.025, 0.018) for t in GO_ROUND)
        for size, turn, aside in ways:  # the hand may go round what it holds, and the circle need not be in the very middle
            if aside is None:
                continue
            middle = np.array([*(d["frame"].p[:2] + aside - frame.p[:2]), low - bottom])
            spin = sk._qz(np.deg2rad(turn))
            q, held = t3d.quaternions.qmult(spin, start.q), t3d.quaternions.quat2mat(spin) @ (start.p - frame.p)
            circle = lambda at: [frame.p + held + middle + size * np.array([np.cos(a), np.sin(a), 0]) for a in np.linspace(at, at + 2 * np.pi, 13)]  # noqa: B023, E731
            if not all(self._ik_ok(env, side, p, q) for p in circle(0)[:12:3]):
                continue
            for ring in map(circle, np.deg2rad([180, 90, -90, 0])):  # start on the robot's side if that works
                if (over := self._both(env, {side: (ring[0] + UP * (rim + 0.015 - low), q)}, 15 + abs(turn) // 3)) is not None:
                    break
            else:
                continue
            yield over
            yield self._need(self._both(env, {side: (ring[0], q)}, 20), "no way down into it")
            for p in ring[1:] * int(times):
                if (path := self._both(env, {side: (p, q)}, 3) or self._calm_line(env, side, p, q)) is None:
                    break
                yield path
            up = self._both(env, {side: (start.p, start.q)}, 20) or self._shift(env, [side], UP * (rim + 0.03 - low), 20)
            yield self._need(up, "no way up")
            if path is not None:
                return
        raise SkillFailed("the hand cannot follow the circle")

    def insert(self, env, obj, dest):
        """Lower what is held into a tight hole. When it catches, back up a little and feel around the middle in a growing spiral."""
        (side, *_), d = self.holders(env, obj), env.destination(dest)
        self.aim(env, obj)
        self._set_obstacles(env, [d["item"]])
        self._target_obstacle(False)
        top, half = d["frame"].p + UP * d["size"][2] / 2, obj["size"][2] / 2

        def goal(shift, height, turn=0):
            """The hand's pose that has its lower end, upright, over the hole's middle + shift, at this height above the rim."""
            return self._upright(env, side, obj, top + [*shift, height], turn)[:2]

        def to(*where, steps):
            return self._both(env, {side: goal(*where)}, steps) or self._calm_line(env, side, *goal(*where))

        def end():
            m = env._box_frame(obj).to_transformation_matrix()
            return (m[:3, 3] - m[:3, 2] * half - top)[2]
        depth = self._dip(obj, d, self._tips(env, side) - (env._box_frame(obj).p[2] - half))
        stuck, turns = 0, [t for t in GO_ROUND if self._ik_ok(env, side, *goal((0, 0), -depth, t))] or [0]
        self.tried = 0
        for shift in [np.zeros(2), *(r * np.array([np.cos(a), np.sin(a)]) for r in (0.0015, 0.003, 0.0045) for a in np.arange(6) * np.pi / 3)]:
            self.tried += 1
            if self.tried == 1:
                path = next((path for t in turns if (path := to(shift, 0.006, t, steps=18 + abs(t) // 3)) is not None), None)
            else:
                path = to(shift, 0.006, steps=8)
            for height in [*np.arange(0.0, -depth, -0.006), -depth]:
                if path is None:
                    break
                yield path
                if end() > height + 0.009:  # the hand went down and it did not
                    break
                path = to(shift, height, steps=5)
            else:
                if path is not None:
                    yield path
            if -end() > min(depth - 0.002, 0.009):  # with a low grip the fingers reach the rim early: it falls the rest of the way
                return
            stuck += path is None
            if stuck == 3:
                break
        yield self._need(self._up(env, side), "no way up")  # out of the hole, so that the next try does not carry it through the wall
        raise SkillFailed("it does not go in")

    def tip_over(self, env, obj):
        """Topple something that stands, with closed fingers high up on its side."""
        self.aim(env, obj)
        self._set_obstacles(env)
        frame, height, poses = env._box_frame(obj), obj["size"][2], []
        rot, near = frame.to_transformation_matrix()[:3, :3], np.sign(frame.p[1]) or 1.0
        others = [env._box_frame(p).p[:2] for it in env.items if it is not obj and it["kind"] != "surface" and not env.is_hidden(it) for p in env.solids(it)]
        high = frame.p + UP * (0.30 * height)
        thin = int(np.argmin(obj["size"][:2]))  # it falls most easily over its long edge
        ways = [s * rot[:, i] for i in (thin, 1 - thin) for s in (1, -1)]
        for way in sorted(ways, key=lambda w: -w[0] * 0.2 + near * w[1] * 0.1):
            way = np.array([*way[:2], 0]) / np.linalg.norm(way[:2])
            half = np.abs(rot.T @ way) @ (obj["size"] * [1, 1, 0]) / 2
            lands = frame.p + way * height * 0.8
            if not self._over_table(env, lands) or any(np.linalg.norm(o - lands[:2]) < height * 0.5 + 0.03 for o in others):
                continue
            ahead = np.arctan2(way[1], way[0])
            for s, q, a in self._touch_poses(env, obj, [((ahead + k * np.pi / 2 + np.pi / 2) % np.pi) - np.pi / 2 for k in (0, 1)]):
                behind = high - way * (half + 0.05) - a * sk.PAD
                poses.append((s, q, [behind + UP * 0.06, behind, high + way * (half + 0.03) - a * sk.PAD]))
        side = None
        for side, what in self._touch(env, obj, poses, (2,)):
            if what is None:
                yield self._grip(env, "close", [side], 10)
            elif isinstance(what, tuple):
                yield self._need(self._line(env, side, *what), "no straight way for the hand")
            else:
                yield what
        yield self._up(env, side)
        yield [env.hold_action] * 8

    def sweep(self, env, objs, spot):
        """One stroke over the table with the broad side of a closed hand: from behind the farthest object to the spot,
        taking along what lies on the way."""
        far = {o["key"]: np.linalg.norm(env._box_frame(o).p[:2] - spot) for o in objs}
        order = [o for o in sorted(objs, key=lambda o: -far[o["key"]]) if far[o["key"]] > SWEPT - 0.01]
        for i, obj in enumerate(order):
            try:
                yield from self._stroke(env, obj, objs, spot)
                return
            except SkillFailed as e:
                if "reach" not in str(e) or i == len(order) - 1:
                    raise

    def _stroke(self, env, obj, objs, spot):
        self.aim(env, obj)
        self._without(env, [o for o in objs if o is not obj], super()._set_obstacles)
        frame = env._box_frame(obj)
        way = np.array([*(np.asarray(spot, float) - frame.p[:2]), 0.0])
        dist = np.linalg.norm(way)
        way, half = way / dist, max(obj["size"][:2]) / 2
        low = np.array([*frame.p[:2], frame.p[2] - obj["size"][2] / 2 + (0.030 if hasattr(env.robot, "grippers") else 0.038)])
        ahead, poses = np.arctan2(way[1], way[0]), []
        for angles in ([0, 20, -20, 40, -40], [60, -60, 90]):  # the broad side first
            for s, q, a in self._touch_poses(env, obj, [((ahead + k + np.pi / 2) % np.pi) - np.pi / 2 for k in np.deg2rad(angles)]):
                behind = low - way * (half + 0.045) - a * sk.PAD
                poses.append((s, q, [behind + UP * sk.PRE_GRASP, behind, low + way * (dist - half - 0.012) - a * sk.PAD]))
        for side, what in self._touch(env, obj, poses, (2,)):
            if what is None:
                yield self._grip(env, "close", [side], 10)
            elif isinstance(what, tuple):
                yield self._need(self._calm_line(env, side, *what) or self._both(env, {side: what}, 40), "no straight way along the table")
            else:
                yield what
        yield self._up(env, side)

    def _up(self, env, side):
        """Off the table again, by whichever way there is."""
        back = -t3d.quaternions.quat2mat(self.hand(env, side).q) @ self._local_approach(env, side)
        ways = (UP * 0.10, UP * 0.06, back * 0.10, back * 0.06, UP * 0.06 + [-0.05, 0, 0], UP * 0.03)
        return self._need(next((path for by in ways if (path := self._shift(env, [side], by, 15)) is not None), None), "no way up")

    def turn_body(self, env, degrees):
        """Turn the body on the spot, with the arms at rest."""
        yield from self.home(env)
        key = "yaw" if "yaw" in env.body.fields else "waist"
        self.turned = env.body_pose.get(key, 0.0)
        yield self._drive(env, env.body_pose | {key: self.turned + np.deg2rad(degrees)})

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


def _swings(values, least):
    """How often a value turns around after moving at least that far."""
    turns, way, far = 0, 0, values[0]
    for v in values:
        if way == 0 and abs(v - far) > least:
            way, far = np.sign(v - far), v
        elif way * (v - far) > 0:
            far = v
        elif way * (far - v) > least:
            turns, way, far = turns + 1, -way, v
    return turns


def _hovered(ep, before, obj):
    """A hand stayed within 4 cm sideways of the object, above it, for the last second, and nothing touched it."""
    env, last = ep.env, ep.trace[-CONTROL_HZ + 2:]
    tips = {s: np.array([t["tips"][s] for t in last]) - env._box_frame(obj).p for s in env.arm_sides}
    near = any((np.linalg.norm(v[:, :2], axis=1) < 0.04).all() and (v[:, 2] > 0).all() and (v[:, 2] < 0.16).all() for v in tips.values())
    return near and not any(t["touched"] for t in ep.trace) and ep.moved(before, obj) < 0.01


def _circled(ep, before, obj):
    best = 0
    for s in ep.env.arm_sides:
        v = np.array([t["tips"][s] for t in ep.trace])[:, :2] - ep.env._box_frame(obj).p[:2]
        close = np.linalg.norm(v, axis=1) < 0.08
        turn = (np.diff(np.unwrap(np.arctan2(v[:, 1], v[:, 0]))) * close[1:])
        best = max(best, abs(turn[np.linalg.norm(v[1:], axis=1) > 0.02].sum()))
    return best > np.deg2rad(300) and ep.moved(before, obj) < 0.01


def _pressed(ep, before, obj, seconds=1.0):
    return sum(t["touched"] for t in ep.trace) >= 0.8 * seconds * CONTROL_HZ and ep.moved(before, obj) < 0.02


def _waved(ep, before, times=2):
    return any(_swings(np.array([t["tips"][s][1] for t in ep.trace]), 0.05) >= 2 * times - 1 for s in ep.env.arm_sides)


def _shaken(ep, before, obj, times=3):
    at = np.array([t["pose"][:3, 3] for t in ep.trace])
    return _held(ep, before, obj) and max(_swings(at[:, i], 0.02) for i in (0, 1, 2)) >= 2 * times - 1


def _tipped(ep, before, obj, degrees=70):
    lean = np.array([np.arccos(np.clip(before["up"][obj["key"]] @ t["pose"][:3, :3] @ before["own_up"][obj["key"]], -1, 1)) for t in ep.trace])
    return _held(ep, before, obj) and np.rad2deg(lean.max()) > 0.8 * degrees and np.rad2deg(lean[-1]) < 15


def _shown(ep, before, obj):
    z = np.array([t["pose"][2, 3] for t in ep.trace])
    return _held(ep, before, obj) and z[-1] - z[0] > 0.04 and np.ptp(z[-CONTROL_HZ + 3:]) < 0.01


def _dragged(ep, before, obj, spot):
    return _near(ep, before, obj, spot) and max(t["pose"][2, 3] for t in ep.trace) - before["z"][obj["key"]] < 0.02


def _wiped(ep, before, obj, dest, strokes=2):
    d, half = ep.env.destination(dest), obj["size"][2] / 2
    top = d["frame"].p[2] + d["size"][2] / 2
    at = np.array([t["pose"][:3, 3] for t in ep.trace if t["pose"][2, 3] - half - top < 0.012])
    return _held(ep, before, obj) and len(at) > 5 and max(_swings(at[:, i], 0.025) for i in (0, 1)) >= 2 * strokes - 2


def _pulled(ep, before, obj, by):
    """It went most of the way along the axis, not sideways or up, and is still in the hand."""
    by = ep.hands.vector(ep.env, obj, by)
    at = np.array([t["pose"][:3, 3] for t in ep.trace])
    off = at[-1] - at[0] - by
    return _held(ep, before, obj) and np.linalg.norm(off) < max(0.012, 0.15 * np.linalg.norm(by)) and np.ptp(at[:, 2]) < 0.015


def _twisted(ep, before, obj, degrees):
    return _turned(ep, before, obj, degrees) and np.ptp([t["pose"][2, 3] for t in ep.trace]) < 0.015


def _dip(ep, obj, dest):
    """For every moment: how far its lower end was below the rim, and where it was from the container's middle."""
    d = ep.env.destination(dest)
    ends = np.array([t["pose"][:3, 3] - t["pose"][:3, 2] * obj["size"][2] / 2 for t in ep.trace]) - d["frame"].p
    return d["size"][2] / 2 - ends[:, 2], ends[:, :2]


def _stirred(ep, before, obj, dest, times=2):
    deep, at = _dip(ep, obj, dest)
    at = at[(deep > 0.008) & (np.abs(at) < ep.env.destination(dest)["size"][:2] / 2).all(1)]
    if len(at) < 10:
        return False
    at = at - (at.max(0) + at.min(0)) / 2  # round the middle of its own path
    turn = np.diff(np.unwrap(np.arctan2(at[:, 1], at[:, 0]))) * (np.linalg.norm(at, axis=1) > 0.010)[1:]
    return _held(ep, before, obj) and abs(turn.sum()) > 2 * np.pi * (times - 0.25)


def _inserted(ep, before, obj, dest):
    (*_, deep), (*_, at) = _dip(ep, obj, dest)
    return _held(ep, before, obj) and deep > 0.004 and (np.abs(at) < ep.env.destination(dest)["size"][:2] / 2).all()


def _toppled(ep, before, obj):
    up = ep.env._box_frame(obj).to_transformation_matrix()[:3, :3] @ before["own_up"][obj["key"]]
    return up[2] < 0.5 and ep.hands._over_table(ep.env, ep.env._box_frame(obj).p)


def _farthest(ep, objs, spot, xy=None):
    return max(np.linalg.norm((xy[o["key"]] if xy else ep.env._box_frame(o).p[:2]) - spot) for o in objs)


def _swept(ep, before, objs, spot):
    """All are there, or something came at least 1 cm nearer."""
    return _farthest(ep, objs, spot) < SWEPT or any(_farthest(ep, [o], spot) < _farthest(ep, [o], spot, before["xy"]) - 0.01 for o in objs)


def _body_turned(ep, before, degrees):
    key = "yaw" if "yaw" in ep.env.body.fields else "waist"
    return _arrived(ep, before) and abs(ep.env.body_pose[key] - ep.hands.turned - np.deg2rad(degrees)) < 0.05


def _ready(ep, before, obj, **_):
    took = ep.hands.took
    return all(np.linalg.norm(ep.hands.hand(ep.env, s).p - p) < sk.PRE_GRASP + 0.03 for s, (p, _) in took["hands"].items())


ATOMIC = [
    Skill("home", (), "move the arms back to the start", _rested),
    Skill("go_to", ("obj", "dest?"), "go to the {obj}", _arrived, can="moving body"),
    Skill("reach", ("obj", "dest?", "end?", "then?"), "reach for the {obj}", _ready, needs=("free hand", "loose {obj}"), gives=("+aimed {obj}",)),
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
    Skill("press", ("obj", "seconds?"), "press the {obj}", _pressed, needs=("free hand", "loose {obj}"), retry=True),
    Skill("point_at", ("obj",), "point at the {obj}", _hovered, needs=("free hand", "loose {obj}"), retry=True),
    Skill("circle", ("obj",), "draw a circle above the {obj}", _circled, needs=("free hand", "loose {obj}"), retry=True),
    Skill("wave", ("times?",), "wave", _waved, needs=("free hand",), retry=True),
    Skill("shake", ("obj", "times?"), "shake the {obj}", _shaken, needs=("held {obj}",)),
    Skill("tilt", ("obj", "degrees?"), "tip the {obj} over and back", _tipped, needs=("held {obj}",)),
    Skill("show", ("obj",), "hold up the {obj}", _shown, needs=("held {obj}",)),
    Skill("drag", ("obj", "spot"), "drag the {obj} to {spot}", _dragged, needs=("held {obj}",)),
    Skill("pull", ("obj", "by"), "pull the {obj}", _pulled, needs=("held {obj}",)),
    Skill("twist", ("obj", "degrees"), "twist the {obj} by {degrees} degrees", _twisted, needs=("held {obj}",)),
    Skill("stir", ("obj", "dest", "times?"), "stir with the {obj} {dest}", _stirred, needs=("held {obj}", "over {obj}")),
    Skill("insert", ("obj", "dest"), "push the {obj} into the hole {dest}", _inserted, needs=("held {obj}", "over {obj}")),
    Skill("tip_over", ("obj",), "tip the {obj} over", _toppled, needs=("free hand", "loose {obj}"), retry=True),
    Skill("sweep", ("objs", "spot"), "sweep {objs} to {spot}", _swept, needs=("free hand",)),
    Skill("wipe", ("obj", "dest", "strokes?"), "rub the {obj} back and forth {dest}", _wiped, needs=("held {obj}", "over {obj}")),
    Skill("drop", ("obj", "dest"), "drop the {obj} {dest}", _at, needs=("held {obj}", "over {obj}"), gives=("-held {obj}", "-over {obj}")),
    Skill("turn_body", ("degrees",), "turn by {degrees} degrees", _body_turned, can="moving body"),
    Skill("wait", ("seconds",), "wait", lambda ep, b, seconds: True),
]


def _pick(ep, obj, dest=None, end=False, then=None):
    if ep.hands.holders(ep.env, obj):
        return []
    go = [("go_to", dict(obj=obj, again=ep.tries - 1))] if ep.env.body is not None else []  # a retry stands a little differently
    return [*go, ("reach", dict(obj=obj, dest=dest, end=end, then=then)), ("grasp", dict(obj=obj)), ("lift", dict(obj=obj))]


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
    _need_open(env, obj, dest)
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


def _go(ep, obj, dest=None):
    return [("go_to", dict(obj=obj, dest=dest) if dest else dict(obj=obj, again=ep.tries - 1))] if ep.env.body is not None else []


def _clear_hands(ep, obj):
    """After a failed try: put down what is still held, so that the rule can start over."""
    return [("set_down", dict(obj=obj)), ("release", dict(obj=obj)), ("retreat", dict(obj=obj))] if ep.hands.holders(ep.env, obj) else []


def _reorient(ep, obj, degrees):
    env = ep.env
    angle = lambda: np.arctan2(*env._box_frame(obj).to_transformation_matrix()[[1, 0], 0])  # noqa: E731
    if ep.tries == 1 or not hasattr(ep, "wanted"):
        ep.wanted, ep.share = angle() + np.deg2rad(degrees), 1.0
    elif ep.last_failure and ep.last_failure[0] == "turn":
        ep.share = 0.5  # the wrist could not turn that far: go in two or three goes
    left = (ep.wanted - angle() + np.pi) % (2 * np.pi) - np.pi
    if abs(left) < np.deg2rad(8):
        return _clear_hands(ep, obj)
    return [*_clear_hands(ep, obj), ("home", {}), ("pick", dict(obj=obj)), ("turn", dict(obj=obj, degrees=float(round(np.rad2deg(left) * (ep.share if abs(left) > 0.4 else 1))))),
            ("set_down", dict(obj=obj)), ("release", dict(obj=obj)), ("retreat", dict(obj=obj))]


def _was_turned(ep, before, obj, degrees):
    m = ep.env._box_frame(obj).to_transformation_matrix()
    off = (np.arctan2(m[1, 0], m[0, 0]) - ep.wanted + np.pi) % (2 * np.pi) - np.pi
    return not _held(ep, before, obj) and abs(off) < np.deg2rad(15)


def _drag_to(ep, obj, spot):
    return [*_clear_hands(ep, obj), ("home", {}), *_go(ep, obj), ("reach", dict(obj=obj)), ("grasp", dict(obj=obj)), ("drag", dict(obj=obj, spot=spot)),
            ("release", dict(obj=obj)), ("retreat", dict(obj=obj))]


def _need_open(env, obj, dest):
    if dest["dest"] and "joint" in (item := env.find(dest["dest"])) and env.destination(dest)["size"][0] < max(obj["size"][:2]) + 0.02:
        raise SkillFailed(f"the {item['name']} is not open")


def _drop_in(ep, obj, dest):
    if ep.env.goal_met(dest):
        return []
    _need_open(ep.env, obj, dest)
    both = dict(obj=obj, dest=dest)
    return [*_clear_hands(ep, obj), ("home", {}), ("pick", both), *_go(ep, obj, dest), ("move_over", both), ("drop", both)]


def _and_back(what, **more):
    """Pick something up, do one thing with it, and put it back where it was."""
    def parts(ep, obj, **args):
        place = ep.where_is(obj) if not ep.hands.holders(ep.env, obj) else ep.first_place[obj["key"]]
        return [("home", {}), ("pick", dict(obj=obj)), (what, dict(obj=obj, **more, **args)), ("put", dict(obj=obj, dest=place))]
    return parts


def _with_over(what):
    """Pick something up, do one thing with it above a place, and put it back where it was."""
    def parts(ep, obj, dest):
        place, both = ep.where_is(obj), dict(obj=obj, dest=dest)
        return [("home", {}), ("pick", both), *_go(ep, obj, dest), ("move_over", both), (what, dict(obj=obj) if what == "tilt" else both),
                ("put", dict(obj=obj, dest=place))]
    return parts


def _let_go(ep, obj):
    return [("release", dict(obj=obj)), ("retreat", dict(obj=obj))]


def _get_off(ep, obj):
    """Free the hand from a handle after a failed try, held or only beside it, or going home would drag it along."""
    return _let_go(ep, obj) if ep.hands.holders(ep.env, obj) else [("retreat", dict(obj=obj))] if ep.tries > 1 and ep.hands.beside(ep.env, obj) else []


def _slide(to):
    """Take a drawer by its handle and slide it until it is `to` m open. Goes on from wherever it is now."""
    def parts(ep, obj):
        by, free = to - ep.env.joint_at(obj["of"]), _get_off(ep, obj)
        if abs(by) < 0.01 and (to > 0 or abs(by) < CLOSED):
            return free
        if to == 0 and ep.tries == 2 and by < -0.03:  # closing needs no grip: push the handle, 8 mm further than it goes, for the fingers' thickness
            return [*free, ("home", {}), *_go(ep, obj), ("push", dict(obj=obj, spot=(ep.env._box_frame(obj).p + ep.hands.axis(ep.env, obj) * (by - 0.008))[:2]))]
        goes = 1 if ep.tries < 3 else 2  # two shorter pulls, with a new grasp in between, if no hand can go all the way
        one = [("home", {}), *_go(ep, obj), ("reach", dict(obj=obj, then=dict(by=ep.hands.axis(ep.env, obj) * by / goes))), ("grasp", dict(obj=obj)),
               ("pull", dict(obj=obj, by=by / goes)), *_let_go(ep, obj)]
        return [*free, *one * goes]
    return parts


def _turn_knob(ep, obj, degrees):
    """Turn a knob until its mark is at `degrees`, in two goes if no hand can turn that far."""
    left = float(np.rad2deg(np.deg2rad(degrees) - ep.env.joint_at(obj["of"])))
    free = _get_off(ep, obj)
    if abs(left) < 5:
        return free
    goes = 1 if ep.tries == 1 else min(ep.tries, 3)
    one = [("home", {}), *_go(ep, obj), ("reach", dict(obj=obj, then=dict(degrees=left / goes))), ("grasp", dict(obj=obj)), ("twist", dict(obj=obj, degrees=left / goes)), *_let_go(ep, obj)]
    return [*free, *one * goes]


def _fetch(ep, obj, dest):
    """Pick it up for a job over dest. If no grasp suits both places: any grasp, and then by way of the middle of the table."""
    if ep.last_failure and ep.last_failure[0] == "reach" and "also" in ep.last_failure[1] and ep.tries > 1:
        try:
            spot = ep.free_spot(obj, middle=True, choice=ep.tries - 3) if ep.tries > 2 else None
        except SkillFailed:
            spot = None
        if spot is None:
            return [("home", {}), ("pick", dict(obj=obj, then=dict(into=dest)))]
        middle = dict(object=obj["key"], dest=None, slot=None, spot=spot, relay=True)
        return [("home", {}), ("put", dict(obj=obj, dest=middle)), ("home", {}), ("pick", dict(obj=obj, dest=dest, then=dict(into=dest)))]
    return [("home", {}), ("pick", dict(obj=obj, dest=dest, then=dict(into=dest)))]


def _stir_in(ep, obj, dest, times=2):
    both = dict(obj=obj, dest=dest)
    if ep.tries == 1:
        ep.stirrer_from = ep.first_place[obj["key"]] if ep.hands.holders(ep.env, obj) else ep.where_is(obj)
    back = [("put", dict(obj=obj, dest=ep.stirrer_from))]
    return [*(back if ep.tries > 1 else []), *_fetch(ep, obj, dest), *_go(ep, obj, dest), ("move_over", both), ("stir", dict(both, times=times)), *back]


def _insert_in(ep, obj, dest):
    if ep.env.goal_met(dest):
        return []
    both = dict(obj=obj, dest=dest)
    pick = [] if ep.hands.holders(ep.env, obj) else _fetch(ep, obj, dest)
    return [*pick, *_go(ep, obj, dest), ("move_over", both), ("insert", both), ("release", dict(obj=obj)), ("retreat", dict(obj=obj))]


def _put_in_drawer(ep, obj, dest):
    handle = ep.env.find(dest["dest"])["handle"]
    return [("open_drawer", dict(obj=handle)), ("home", {}), ("put", dict(obj=obj, dest=dest)), ("home", {}), ("close_drawer", dict(obj=handle))]


def _gather(ep, objs, dest):
    return [("put", dict(obj=o, dest=dest | dict(object=o["key"]))) for o in objs]


def _unstack(ep, objs):
    """From the top down, each to a free place."""
    order = sorted(objs, key=lambda o: -ep.env._box_frame(o).p[2])
    return [("put_aside", dict(obj=o)) for o in order[:-1]]


def _put_aside(ep, obj):
    return [("put", dict(obj=obj, dest=dict(object=obj["key"], dest=None, slot=None, spot=ep.free_spot(obj), anywhere=True)))]


def _cycle(ep, objs):
    """Each goes where the next one was."""
    at = [ep.where_is(o) for o in objs]
    aside = dict(object=objs[-1]["key"], dest=None, slot=None, spot=ep.free_spot(objs[-1]), anywhere=True)
    moves = [("put", dict(obj=o, dest=to | dict(object=o["key"]))) for o, to in zip(objs[-2::-1], at[:0:-1])]
    return [("put", dict(obj=objs[-1], dest=aside)), *moves, ("put", dict(obj=objs[-1], dest=at[0] | dict(object=objs[-1]["key"])))]


def _line_up(ep, objs):
    """Side by side in a row, from the left, across the middle of the table."""
    x0, gap = ep.env.tabletop_center_in_world[0] - 0.06, max(max(o["size"][:2]) for o in objs) + 0.09
    spots = [[float(x0), float((len(objs) - 1) * gap / 2 - i * gap)] for i in range(len(objs))]
    order = sorted(objs, key=lambda o: -ep.env._box_frame(o).p[1])
    return [("put", dict(obj=o, dest=dict(object=o["key"], dest=None, slot=None, spot=s))) for o, s in zip(order, spots)]


def _nudge(ep, obj, by):
    return [("push", dict(obj=obj, spot=ep.env._box_frame(obj).p[:2] + np.asarray(by, float)))]


COMPOSITE = [
    Skill("pick", ("obj", "dest?", "end?", "then?"), "pick up the {obj}", _held, needs=("free hand",), gives=("+held {obj}",), parts=_pick, retry=True),
    Skill("place", ("obj", "dest"), "place the {obj} {dest}", _at, needs=("held {obj}",), gives=("-held {obj}",), parts=_place),
    Skill("put", ("obj", "dest"), "put the {obj} {dest}", _at, parts=_put, retry=True, gives=("-held {obj}",)),
    Skill("put_back", ("obj",), "put the {obj} back where it was", lambda ep, b, obj: ep.env.goal_met(ep.first_place[obj["key"]]),
          parts=lambda ep, obj: [("put", dict(obj=obj, dest=ep.first_place[obj["key"]]))]),
    Skill("swap", ("obj", "other"), "swap the {obj} and the {other}", lambda ep, b, obj, other: True, parts=_swap),
    Skill("stack", ("objs",), "stack them: {objs}", lambda ep, b, objs: True, parts=_stack),
    Skill("unstack", ("objs",), "take them off each other: {objs}", lambda ep, b, objs: True, parts=_unstack),
    Skill("put_aside", ("obj",), "put the {obj} aside", lambda ep, b, obj: ep.moved(b, obj) > 0.04, parts=_put_aside),
    Skill("gather", ("objs", "dest"), "gather {objs} {dest}", lambda ep, b, objs, dest: all(ep.env.goal_met(dest | dict(object=o["key"])) for o in objs), parts=_gather),
    Skill("cycle", ("objs",), "move each to the next one's place: {objs}", lambda ep, b, objs: True, parts=_cycle),
    Skill("line_up", ("objs",), "line up {objs}", lambda ep, b, objs: np.ptp([ep.env._box_frame(o).p[0] for o in objs]) < 0.05, parts=_line_up),
    Skill("reorient", ("obj", "degrees"), "turn the {obj} on the table by {degrees} degrees", _was_turned, parts=_reorient, retry=True),
    Skill("drag_to", ("obj", "spot"), "drag the {obj} along the table to {spot}", lambda ep, b, obj, spot: _near(ep, b, obj, spot) and not _held(ep, b, obj), parts=_drag_to, retry=True),
    Skill("drop_in", ("obj", "dest"), "drop the {obj} {dest}", _at, parts=_drop_in, retry=True, gives=("-held {obj}",)),
    Skill("nudge", ("obj", "by"), "nudge the {obj}", lambda ep, b, obj, by: 0.4 * np.linalg.norm(by) < ep.moved(b, obj), needs=("free hand", "loose {obj}"), parts=_nudge),
    Skill("shake_it", ("obj", "times?"), "pick up the {obj}, shake it and put it back", lambda ep, b, obj, times=3: ep.moved(b, obj) < 0.04, parts=_and_back("shake")),
    Skill("show_it", ("obj",), "hold up the {obj} and put it back", lambda ep, b, obj: ep.moved(b, obj) < 0.04, parts=_and_back("show")),
    Skill("pour_over", ("obj", "dest"), "tip the {obj} over {dest} and put it back", lambda ep, b, obj, dest: ep.moved(b, obj) < 0.04, parts=_with_over("tilt")),
    Skill("wipe_with", ("obj", "dest"), "wipe with the {obj} {dest} and put it back", lambda ep, b, obj, dest: ep.moved(b, obj) < 0.04, parts=_with_over("wipe")),
    Skill("open_drawer", ("obj",), "open the {obj}", lambda ep, b, obj: ep.env.joint_at(obj["of"]) > 0.06 and not _held(ep, b, obj), needs=("free hand",), parts=_slide(OPENED), retry=True),
    Skill("close_drawer", ("obj",), "close the {obj}", lambda ep, b, obj: ep.env.joint_at(obj["of"]) < 0.01 and not _held(ep, b, obj), needs=("free hand",), parts=_slide(0.0), retry=True),
    Skill("put_in_drawer", ("obj", "dest"), "open the drawer, put the {obj} {dest} and close it",
          lambda ep, b, obj, dest: ep.env.goal_met(dest) and ep.env.joint_at(ep.env.find(dest["dest"])) < 0.01, parts=_put_in_drawer),
    Skill("turn_knob", ("obj", "degrees"), "turn the {obj} to {degrees} degrees",
          lambda ep, b, obj, degrees: abs(np.rad2deg(ep.env.joint_at(obj["of"])) - degrees) < 10 and not _held(ep, b, obj), needs=("free hand",), parts=_turn_knob, retry=True),
    Skill("stir_in", ("obj", "dest", "times?"), "stir with the {obj} {dest} and put it back", lambda ep, b, obj, dest, times=2: ep.env.goal_met(ep.stirrer_from), parts=_stir_in, retry=True),
    Skill("insert_in", ("obj", "dest"), "put the {obj} into the hole {dest}", _at, parts=_insert_in, retry=True, gives=("-held {obj}",)),
    Skill("sweep_to", ("objs", "spot"), "sweep {objs} together at {spot}", lambda ep, b, objs, spot: _farthest(ep, objs, spot) < SWEPT, needs=("free hand",),
          parts=lambda ep, objs, spot: [("home", {}), *[("sweep", dict(objs=objs, spot=spot))] * len(objs)], retry=True),
    Skill("look_around", ("degrees",), "look around", lambda ep, b, degrees: True, can="moving body",
          parts=lambda ep, degrees: [("turn_body", dict(degrees=d)) for d in (degrees, -2 * degrees, degrees)]),
    Skill("repeat", ("times", "steps"), "do this {times} times", lambda ep, b, times, steps: True, parts=lambda ep, times, steps: steps * times),
]
SKILLS = {s.name: s for s in (*ATOMIC, *COMPOSITE)}
JOINTED = dict(open_drawer="slide", close_drawer="slide", turn_knob="turn")
ON_HANDLES = {*JOINTED, "go_to", "reach", "grasp", "pull", "twist", "push", "release", "retreat", "tap", "press", "point_at", "circle"}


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
            given = [given] if not isinstance(given, list) or name in ("stack", "unstack", "cycle", "line_up") else given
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
                args[key] = args[key].get("handle", args[key])
                joint = args[key].get("of", {}).get("joint", {}).get("kind")
                if name in JOINTED and joint != JOINTED[name]:
                    raise PlanError(f"{name} needs a {dict(slide='drawer', turn='knob')[JOINTED[name]]}, not the {args[key]['name']}")
                if joint and name not in ON_HANDLES:
                    raise PlanError(f"{name} does not work on the {args[key]['name']}: it is not something to pick up")
                if args[key]["kind"] != "object" or args[key]["fixed"]:
                    raise PlanError(f"the {args[key]['name']} is not something to pick up")
        if "objs" in args:
            args["objs"] = [self._item(o) for o in args["objs"]]
        if "steps" in args:
            args["steps"], args["times"] = [self._step(s) for s in args["steps"]], int(args["times"])
        if args.get("dest") is not None:
            args["dest"] = self._where(args.get("obj") or args["objs"][0], args["dest"])
            item = self.env.find(args["dest"]["dest"]) if args["dest"]["dest"] else {}
            for skill_name, has, what in (("put_in_drawer", item.get("joint", {}).get("kind") == "slide", "a drawer"), ("insert_in", "opening" in item, "something with a hole"),
                                          ("stir_in", item.get("kind") == "container", "a container")):
                if name == skill_name and not has:
                    raise PlanError(f"{name} needs {what} to go to, not {given['dest']}")
        for key in ("spot", "by"):
            if key in args:
                args[key] = np.array(args[key], float)
        for key in ("degrees", "seconds", "times", "strokes"):
            if key in args and not isinstance(args[key], (int, float)):
                raise PlanError(f"{name}: {key} must be a number, not {args[key]}")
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
                if SKILLS[name].parts and "free hand" not in skill.needs and name != "place" and len(held - {f"held {obj}"}) >= n_hands:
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
        self.first_place = {it["key"]: self.where_is(it) for it in env.objects if "of" not in it and not env.is_hidden(it)}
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
        others = [(env._box_frame(it).p[:2], np.linalg.norm(it["size"][:2]) / 2) for whole in env.items if whole is not obj and not env.is_hidden(whole) for it in env.solids(whole)]
        x0, at = env.tabletop_center_in_world[0], env._box_frame(obj).p[:2]
        # 0.40 and 0.48: R1 Pro's table is farther away, but its arms are not longer
        near = np.array([min(x0 - 0.05, 0.48), 0.0]) if middle else at
        spots = [np.array([x, y]) for x in np.arange(min(x0 - 0.14, 0.40), x0 + 0.06, 0.02) for y in np.arange(-0.10 if middle else -0.30, 0.11 if middle else 0.31, 0.02)]
        clear = [s for s in spots if np.linalg.norm(s - at) > own + 0.05 and all(np.linalg.norm(s - p) > r + own + 0.045 for p, r in others)]
        if not clear:  # look closer: things are boxes, not discs
            def gap(s, it):
                f = env._box_frame(it)
                local = np.abs(t3d.quaternions.quat2mat(f.q).T @ np.array([s[0] - f.p[0], s[1] - f.p[1], 0.0]))[:2]
                return np.linalg.norm(np.maximum(local - np.asarray(it["size"][:2]) / 2, 0))
            around = [part for it in env.items if it is not obj and not env.is_hidden(it) for part in env.solids(it)]
            clear = [s for s in spots if np.linalg.norm(s - at) > own + 0.05 and all(gap(s, it) > own + 0.035 for it in around)]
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
            if isinstance(v, dict) and "of" in v and SKILLS[name].parts:
                return v["of"]["name"]
            return f"{v:.0f}" if key == "degrees" else v["name"] if isinstance(v, dict) else "a spot" if key in ("spot", "by") else str(v)
        return SKILLS[name].say.format(**{k: text(k, v) for k, v in args.items() if k not in ("steps", "then")})

    def _now(self):
        boxes = {it["key"]: self.env._box_frame(it) for it in self.env.items}
        rot = {k: f.to_transformation_matrix() for k, f in boxes.items()}
        return dict(z={k: f.p[2] for k, f in boxes.items()}, xy={k: f.p[:2].copy() for k, f in boxes.items()},
                    yaw={k: np.arctan2(m[1, 0], m[0, 0]) for k, m in rot.items()},
                    sides={it["key"]: self.hands.holders(self.env, it) for it in self.env.objects},
                    up={k: UP for k in rot}, own_up={k: m[:3, :3].T @ UP for k, m in rot.items()})

    def _look(self, obj):
        """What a skill's check may need of one moment: the object's pose, where the fingertips are, whether it is touched."""
        env, tips = self.env, {}
        for s in env.arm_sides:
            hand = self.hands.hand(env, s)
            tips[s] = hand.p + t3d.quaternions.quat2mat(hand.q) @ self.hands._local_approach(env, s) * sk.PAD
        return dict(tips=tips, pose=env._box_frame(obj).to_transformation_matrix() if obj else None, touched=bool(obj) and obj["key"] in env._held())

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
            self.trace = [self._look(args.get("obj"))]
            for action in actions:
                self._step(action, sentence)
                self.trace.append(self._look(args.get("obj")))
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
                if name in ("put", "place", "drop_in", "insert_in"):
                    self.expected[args["obj"]["key"]] = args["dest"]
                elif name in ("grasp", "push", "nudge", "drag_to", "reorient", "tip_over", "sweep"):
                    for o in args.get("objs") or [args["obj"]]:
                        self.expected.pop(o["key"], None)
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
