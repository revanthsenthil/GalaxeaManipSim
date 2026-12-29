"""Policies for LabEnv. Each has reset(env, goal) and act(env, prompt) -> action, or None when it has nothing more to do."""
import contextlib
import io
import sys
from pathlib import Path

import mplib
import numpy as np
import sapien
import transforms3d as t3d
from mplib.collision_detection.fcl import Box
from mplib.pymp import Pose

from galaxea_sim import ASSETS_DIR
from galaxea_sim.planners.bimanual import BimanualPlanner
from galaxea_sim.utils.mplib_utils import get_sim2mplib_mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "xmem"))  # Kalie's planner and G0.5 client live there
import scripted_kitting as sk  # noqa: E402

DROP_GAP = 0.004  # m above a slot or another object at release
TWO_HANDS = 0.40  # m, objects at least this long are carried with both hands
PASS_OVER = 0.20  # m, objects this long are handed over when they have to change sides
REACH = 0.60      # m from a wheeled robot's base to what it works on
CARRY_MARGINS = (0.01, 0.0, -0.01)  # m of clearance around a carried object. Less when it starts out next to something
MAX_STEP = 0.10   # rad per control step on straight moves (1.5 rad/s)
MEET = ((-0.05, 0.22), (-0.12, 0.22), (-0.05, 0.17), (-0.12, 0.17), (0.0, 0.13), (-0.08, 0.13), (-0.14, 0.13))  # m: where hands pass things on
RIM_GAP = 0.015   # m added to the planner's 1 cm above a container's rim, so opening fingers clear the walls


class LabPlanner(BimanualPlanner):
    """Kalie's planner for the robots built by robot_build.py, which may have one arm and a moving body."""

    def __init__(self, env):
        names, path = list(env.active_joint_names), ASSETS_DIR / env.robot.urdf_path
        for side in ("left", "right"):
            has = side in env.arm_sides
            with contextlib.redirect_stdout(io.StringIO()):
                planner = mplib.planner.Planner(urdf=path, srdf=path.with_name("robot_mplib.srdf"), move_group=f"{side}_gripper_link") if has else None
            setattr(self, f"{side}_arm_planner", planner)
            if has:
                order = planner.user_joint_names
        for side in ("left", "right"):
            mask = np.array([not n.startswith(f"{side}_arm_joint") for n in order])
            setattr(self, f"{side}_arm_planner_mask", mask)
        self.sim2mplib_mapping = get_sim2mplib_mapping(names, order)
        self.action_dim = self.left_arm_action_dim + self.right_arm_action_dim + 2
        self.time_step = 1 / env.control_freq

    def get_move_trajectory(self, init_pos, left_result=None, right_result=None):
        def arm_only(side, result):
            if result is None:
                return None
            planner = getattr(self, f"{side}_arm_planner")
            columns = [k for k, i in enumerate(planner.move_group_joint_indices) if planner.user_joint_names[i].startswith(f"{side}_arm")]
            return dict(position=result["position"][:, columns])
        return super().get_move_trajectory(init_pos, arm_only("left", left_result), arm_only("right", right_result))


class ScriptedPolicy(sk.ScriptedPolicy):
    """The kitting planner, aimed at any goal: a container, a tray slot, or the top of another object."""
    name = "scripted"
    retries = True  # a failed pick is tried again with new random choices

    def __init__(self, seed=0):
        super().__init__(seed)
        mplib.set_global_seed(int(seed))  # the motion planner draws its own random numbers

    def reset(self, env, goal):
        self.tries = self.tries + 1 if goal == getattr(self, "goal", None) else 0
        self.goal = goal
        if self.planner is None and hasattr(env.robot, "grippers"):
            self.planner = LabPlanner(env)
        env.target = next(i for i, o in enumerate(env.objects) if o["key"] == goal["object"])
        super().reset(env)

    def act(self, env, prompt=None):
        return super().act(env)[0]

    def _arms(self):
        return [arm for arm in super()._arms() if arm is not None]

    def _arm(self, side):
        return self.planner.left_arm_planner if side == "left" else self.planner.right_arm_planner

    def _near_ik(self, env, side, p, q, start):
        """The joint positions (planner order) nearest to start that put the hand there, or None. Stays on the same fold of the arm."""
        arm, mask = self._arm(side), getattr(self.planner, f"{side}_arm_planner_mask")
        sol, ok, _ = arm.pinocchio_model.compute_IK_CLIK(arm.move_group_link_id, Pose(p=p, q=q), start, mask)
        limits = arm.joint_limits
        if not ok or (sol[~mask] < limits[~mask, 0] - 1e-3).any() or (sol[~mask] > limits[~mask, 1] + 1e-3).any():
            return None
        arm.robot.set_qpos(sol, True)
        return None if arm.check_for_env_collision() or arm.check_for_self_collision() else sol

    def _track(self, env, side, p, q, start):
        """Joint positions (planner order) that bring the hand to this pose in small steps from start, keeping inside the joint
        limits and, with joints to spare, near the arm's home pose. None if it cannot get within 4 mm and 2 deg."""
        arm, free = self._arm(side), np.nonzero(~getattr(self.planner, f"{side}_arm_planner_mask"))[0]
        model, link, names = arm.pinocchio_model, arm.move_group_link_id, arm.user_joint_names
        rest = np.array([env.init_qpos[env.active_joint_names.index(names[i])] for i in free])
        lo, hi = arm.joint_limits[free, 0] + 0.02, arm.joint_limits[free, 1] - 0.02
        sol, goal = np.array(start, float), t3d.quaternions.quat2mat(q)
        for _ in range(12):
            model.compute_forward_kinematics(sol)
            at = model.get_link_pose(link)
            rot = t3d.quaternions.quat2mat(at.q)
            axis, angle = t3d.quaternions.quat2axangle(t3d.quaternions.mat2quat(rot.T @ goal))
            angle = (angle + np.pi) % (2 * np.pi) - np.pi
            error = np.concatenate([rot.T @ (p - at.p), axis * angle])  # in the hand's frame
            if np.linalg.norm(error[:3]) < 0.001 and abs(angle) < 0.005:
                break
            j = model.compute_single_link_jacobian(sol, link, True)[:, free]
            pinv = j.T @ np.linalg.inv(j @ j.T + 1e-4 * np.eye(6))
            step = pinv @ error + (np.eye(len(free)) - pinv @ j) @ (0.1 * (rest - sol[free]))
            sol[free] = np.clip(sol[free] + np.clip(step, -0.15, 0.15), lo, hi)
        return sol if np.linalg.norm(error[:3]) < 0.004 and abs(angle) < 0.035 else None

    def _folds(self, env, side, poses, free=()):
        """Joint positions for the first pose from which the hand can go straight through the others, nearest to now first.
        free: indexes of poses at which the hand may touch the target."""
        mask = getattr(self.planner, f"{side}_arm_planner_mask")
        now = self.there[0] if self.there else self.planner.sim2mplib_mapping(env.robot.get_qpos())
        status, found = self._arm(side).IK(Pose(p=poses[0][0], q=poses[0][1]), now, mask=mask, n_init_qpos=12)
        good = []
        if free and status == "Success":
            self._target_obstacle(False)
        for sol in found if status == "Success" else []:
            cur = sol
            for (p0, q0), (p1, q1) in zip(poses, poses[1:]):
                for t in (0.34, 0.67, 1.0):
                    step = self._near_ik(env, side, p0 + t * (p1 - p0), q1, cur) if cur is not None else None
                    cur = step if step is not None and np.abs(step - cur).max() < 1.0 else None
            if cur is not None:
                good.append(sol)
        if free and status == "Success":
            self._target_obstacle(True)
        return sorted(good, key=lambda sol: np.abs(sol - now)[~mask].max())

    def _to_fold(self, env, side, folds):
        """Collision-free move to one of these joint positions."""
        arm, now = self._arm(side), self.planner.sim2mplib_mapping(env.robot.get_qpos())
        if np.abs(folds[0] - now)[~getattr(self.planner, f"{side}_arm_planner_mask")].max() < 0.05:
            return [env.hold_action[:env.controller.action_dim]]
        for some in (folds[:1], folds[1:]):  # the nearest one alone first: it makes the calmest motion
            if some:
                r = arm.plan_qpos([np.array(f) for f in some], np.clip(now, arm.joint_limits[:, 0], arm.joint_limits[:, 1]), time_step=self.planner.time_step)
                if r["status"] == "Success":
                    start = env.hold_action[:env.controller.action_dim]
                    return self.planner.get_move_trajectory(start, **{f"{side}_result": r})
        return None

    def _line(self, env, side, p, q):
        """Straight hand motion that also never jumps to another fold of the arm (a UR5 has eight per hand pose)."""
        if not hasattr(env.robot, "grippers"):
            return super()._line(env, side, p, q)
        qpos, grip, mask = env.robot.get_qpos(), env.last_gripper_cmd, getattr(self.planner, f"{side}_arm_planner_mask")
        hand = getattr(env.robot, f"{side}_ee_link").entity_pose
        cur, traj = self.planner.sim2mplib_mapping(qpos), []
        q = q if hand.q @ q > 0 else -np.asarray(q)
        for s in np.linspace(0, 1, max(2, int(np.ceil(np.linalg.norm(p - hand.p) / sk.LINE_STEP))) + 1)[1:]:
            between = hand.q + s * (q - hand.q)
            sol = self._near_ik(env, side, hand.p + s * (p - hand.p), between / np.linalg.norm(between), cur)
            if sol is None or np.abs(sol - cur).max() > 0.4:
                return None
            for part in np.linspace(cur[~mask], sol[~mask], int(np.ceil(np.abs(sol - cur).max() / MAX_STEP)) + 1)[1:]:
                arms = dict(left=qpos[env.left_arm_joint_indices], right=qpos[env.right_arm_joint_indices]) | {side: part}
                traj.append(np.concatenate([arms["left"], [grip[0]], arms["right"], [grip[1]]]))
            cur = sol
        return traj

    def _set_obstacles(self, env):
        self._without(env, [it for it in env.items if env.is_hidden(it)], super()._set_obstacles)
        if env.body is not None:  # a body that moves can lean an arm on any part of the table, its near edge too
            board = env.tabletop_center_in_world - [0, 0, 0.015]
            points = sk._box_points(sapien.Pose(board), np.array([env.table_width, env.table_length, 0.03]))
            for arm in self._arms():
                arm.update_point_cloud(points, resolution=sk.GRID / 2, name="board")

    @staticmethod
    def _without(env, some, do):
        """Call do(env) as if some items were not there. env.target is a position in the list, so it moves along."""
        items, index, target = env.items, env.target, env.objects[env.target]
        gone = lambda it: it is not target and any(it is s for s in some)  # noqa: E731
        env.items = [it for it in items if not gone(it)]
        for it in items:  # a drawer's cabinet and handle are not items of their own
            if "joint" in it and not env.is_hidden(it):
                env.items += [it["shell"], *([it["handle"]] if gone(it) == (it["handle"] is target) else [])]
        env.target = next(i for i, it in enumerate(env.objects) if it is target)
        try:
            do(env)
        finally:
            env.items, env.target = items, index

    def _home(self, env):
        """Back to the start pose around the obstacles, not straight through them."""
        if not hasattr(env.robot, "grippers"):
            return super()._home(env)
        now, home, results = env.robot.get_qpos(), np.asarray(env.init_qpos, float), {}
        self._set_obstacles(env)
        self._target_obstacle(True)
        for side in env.arm_sides:
            idx = getattr(env, f"{side}_arm_joint_indices")
            if np.abs(now[idx] - home[idx]).max() < 0.05:
                continue
            arm, goal = self._arm(side), now.copy()
            goal[idx] = home[idx]
            start, goal = (np.clip(self.planner.sim2mplib_mapping(q), arm.joint_limits[:, 0], arm.joint_limits[:, 1]) for q in (now, goal))
            r = arm.plan_qpos([goal], start, time_step=self.planner.time_step)
            if r["status"] != "Success":
                return super()._home(env)
            results[f"{side}_result"] = r
        return list(self.planner.get_move_trajectory(env.hold_action, **results)) if results else None

    def _grasps(self, env, obj):
        cands = super()._grasps(env, obj)
        if hasattr(env.robot, "grippers"):  # mostly from above, as a person would
            cands.sort(key=lambda c: c[3][2] + self.rng.uniform(0, 0.5))
        return cands

    def _stages(self, env):
        self.folds, self.there, self.dropping = [], None, None
        obj, d = env.objects[env.target], env.destination(self.goal)
        dest = d["frame"].p + [0, 0, d["size"][2] / 2]
        length, at = max(obj["size"][:2]), env._box_frame(obj).p
        if len(env.arm_sides) == 2 and length >= TWO_HANDS:
            yield from self._together(env, obj)
            return
        if len(env.arm_sides) == 2 and length >= PASS_OVER and at[1] * dest[1] < 0 and min(abs(at[1]), abs(dest[1])) > 0.15:
            yield from self._pass_over(env, obj)
            return
        if env.body is not None and np.linalg.norm(at[:2] - [env.body.home["x"], env.body.home["y"]]) > 1.6:
            self.stage = "out of reach"
            return
        self.ride = env.body is not None and (self.tries > 0 or not self._same_stand(self._stand(env, at), self._stand(env, dest)))
        start = None if env.body is None else self._stand(env, at)
        if start and self.tries:  # what failed from here may work from a slightly different spot
            stands = list(self._stands(env, at, "left" if at[1] > 0 else "right"))
            start = stands[self.tries % len(stands)]
        if start and not self._same_stand(env.body_pose, start):
            self.stage = "home"
            if home := self._home(env):
                yield home
            self.stage = "drive"
            yield self._drive(env, start)
        last = None
        for traj in super()._stages(env):
            if self.stage == "settle" and last == "release" and hasattr(env.robot, "grippers"):
                # no straight way up: leave along the fingers or a little, anything but sweeping the object away on the way home
                hand = getattr(env.robot, f"{self.side}_ee_link").entity_pose
                back = -t3d.quaternions.quat2mat(hand.q)[:, 0]
                for away in (back * 0.10, [0, 0, 0.10], back * 0.06, [0, 0, 0.05]):
                    if (path := self._both(env, {self.side: (hand.p + away, hand.q)}, 15)) is not None:
                        yield path
                        traj = [env.hold_action] * sk.SETTLE_STEPS
                        break
            last = self.stage
            yield traj
            if self.stage == "lift" and self.ride:
                self.stage = "drive with it"
                if (ride := self._carry_to(env, dest, self.side, obj)) is None:
                    self.stage = "carry IK"
                    break
                yield ride
                self.ride = False
        self.folds = []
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
        go = lambda: self._to_fold(env, side, self.folds) if self.folds else sk.ScriptedPolicy._move(self, env, side, p, q)  # noqa: E731
        if self.stage != "carry":
            return go()
        obj = env.objects[env.target]
        arm = self._arm(side)
        held = getattr(env.robot, f"{side}_ee_link").entity_pose.inv() * env._box_frame(obj)
        for margin in CARRY_MARGINS:
            arm.update_attached_object(Box(np.maximum(obj["size"] + margin, 0.005)), Pose(held.p, held.q), name="held")
            try:
                traj = go()
            finally:
                arm.detach_object("held", also_remove=True)
            if traj is not None:
                return traj
        return None

    # ---- moving the body ----
    @staticmethod
    def _stand(env, p, side=None):
        """Body pose from which this point is comfortable to reach (chosen by trying a grid of poses): near what
        is on the table, turned to what is beside it, and lower for what is lower. side: the hand that will do it."""
        home, table = env.body.home, env.tabletop_center_in_world
        pose, beside = dict(home), abs(p[1]) > env.table_length / 2 or p[0] < table[0] - env.table_width / 2
        if not beside:
            if "y" in env.body.fields and abs(p[1]) > 0.42:
                pose["y"] = float(np.sign(p[1]) * (abs(p[1]) - 0.25))
            return pose
        side = side or ("left" if p[1] > 0 else "right")
        off, down = 0.12 if side == "left" else -0.12, float(np.clip(((0.80 if env.lab_robot == "tienkung" else 0.76) - p[2]) / 0.32, 0, 1))
        rel = p[:2] - [home["x"], home["y"]]
        angle, dist = np.arctan2(rel[1], rel[0]), np.linalg.norm(rel)
        if env.lab_robot == "tienkung":  # the feet stay: turn the waist, bend the knees and lean
            off *= 1 + 0.8 * down  # low things are easier further out to the side
            turn = angle - np.arcsin(np.clip(off / dist, -1, 1))
            return pose | dict(waist=float(turn), height=0.85 - 0.20 * down, lean=0.35 + 0.25 * down)
        ahead, across = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
        spot = p[:2] - REACH * ahead - off * across
        low = dict(galbot=(0.85, 0.30), agibot=(0.15, 0.60))[env.lab_robot]
        return pose | dict(x=float(spot[0]), y=float(spot[1]), yaw=float(angle), height=home["height"] + (low[0] - home["height"]) * down,
                           lean=home["lean"] + (low[1] - home["lean"]) * down)

    @staticmethod
    def _same_stand(a, b):
        return all(abs(a[k] - b[k]) < 0.06 for k in a)

    def _go(self, env, goal, side=None, arm=None, via=None):
        """Drive, turn, crouch or lean to a body pose. The arms keep still, or side's joints go to `arm` on the way, through `via`."""
        start, rate = dict(env.body_pose), dict(x=0.35, y=0.35, yaw=0.9, height=0.16, lean=0.5, waist=0.9)
        seconds = max(abs(goal[k] - start[k]) / rate[k] for k in goal) * 1.5 + 0.4
        ease = lambda t: (lambda u: u * u * (3 - 2 * u))(min(max(t, 0.0), 1.0))  # noqa: E731
        # rise before turning and sink after it, so that nothing sweeps the table
        sinks = goal["height"] < start["height"] - 0.02 or goal["lean"] > start["lean"] + 0.02
        upright = lambda t: ease((t - 0.35) / 0.65) if sinks else ease(t / 0.65)  # noqa: E731
        stand_up = env.lab_robot == "tienkung"  # legs: straighten up, turn, then bend down again
        stand_up = stand_up and abs(goal["waist"] - start["waist"]) > 0.5
        seconds *= 1.5 if stand_up else 1
        base, out = env.hold_action[:env.controller.action_dim], []
        if side:
            n_left = len(env.left_arm_joint_indices)
            part = slice(0, n_left) if side == "left" else slice(n_left + 1, -1)
            stops = [base[part].copy(), *([via] if via is not None else []), np.asarray(arm)]
            seconds = max(seconds, 1.5 * sum(np.abs(b - a).max() for a, b in zip(stops, stops[1:])))
        n = int(np.ceil(seconds * env.control_freq))
        for k in range(1, n + 1):
            t, action = k / n, base.copy()
            pose = {f: start[f] + (goal[f] - start[f]) * (upright(t) if f in ("height", "lean") else ease(t)) for f in goal}
            if stand_up:
                u, turned = ease(min(t, 1 - t) / 0.3), ease((t - 0.2) / 0.6)
                pose = {f: start[f] + (goal[f] - start[f]) * turned for f in goal}
                pose.update(height=pose["height"] + (0.97 - pose["height"]) * u, lean=pose["lean"] * (1 - u))
            elif abs(goal["yaw"] - start["yaw"]) > 0.5:  # back away from the table while the hands swing past it
                pose["x"] -= 0.25 * np.sin(np.pi * t) ** 2
            if side:
                leg = min(int(t * (len(stops) - 1)), len(stops) - 2)
                action[part] = stops[leg] + (stops[leg + 1] - stops[leg]) * ease(t * (len(stops) - 1) - leg)
            out.append(np.concatenate([action, env.body_joints(**pose)]))
        return [*out, out[-1][:env.controller.action_dim]]  # the last one is the arms alone, for the check that they arrived

    def _drive(self, env, goal):
        path = self._go(env, goal)
        env.body_pose = dict(goal)
        return path

    def _planner_qpos(self, env, body, side=None, arm=None):
        """The robot's joints in planner order, with the body (and one arm) somewhere else."""
        q = env.robot.get_qpos().copy()
        q[env.torso_joint_indices] = body
        if side:
            q[getattr(env, f"{side}_arm_joint_indices")] = arm
        return self.planner.sim2mplib_mapping(q)

    def _clear(self, env, side, path):
        """Whether the arms touch nothing on the way."""
        n, n_left = env.controller.action_dim, len(env.left_arm_joint_indices)
        part = slice(0, n_left) if side == "left" else slice(n_left + 1, n - 1)
        for action in path[2:-1:4]:
            q = self._planner_qpos(env, action[n:], side, action[part])
            for arm in map(self._arm, env.arm_sides):
                arm.robot.set_qpos(q, True)
                if arm.check_for_self_collision() or arm.check_for_env_collision():
                    return False
        return True

    def _carry_to(self, env, dest, side, obj):
        """Choose where to stand for the drop, how to hold the object there, and move body and arm to it together.
        None if no pose tried lets the arm put the object down."""
        hand = getattr(env.robot, f"{side}_ee_link").entity_pose
        heading = lambda b: b["yaw"] + b["waist"]  # noqa: E731
        home = np.asarray(env.init_qpos, float)[getattr(env, f"{side}_arm_joint_indices")]
        was, self.stage = self.stage, "carry IK"
        idx = [self.planner_names.index(env.active_joint_names[i]) for i in getattr(env, f"{side}_arm_joint_indices")]
        try:
            for goal in self._stands(env, dest, side):
                self.there = (self._planner_qpos(env, env.body_joints(**goal)), sk._qz(heading(goal) - heading(env.body_pose)))
                if (drop := self._drop_pose(env, side, obj, hand.q, hand.p)) is None:
                    continue
                for fold in self.folds[:3]:
                    for via in (None, home):
                        path = self._go(env, goal, side, fold[idx], via)
                        if self._clear(env, side, path):
                            env.body_pose, self.dropping = dict(goal), (*drop, fold)
                            return path
        finally:
            self.there, self.stage = None, was
        return None

    def _stands(self, env, p, side):
        """Body poses to try for a point, the usual one first."""
        yield (usual := self._stand(env, p, side))
        ahead = np.array([np.cos(usual["yaw"]), np.sin(usual["yaw"])])
        for back, up, lean in ((0.07, 0, 0), (-0.07, 0, 0), (0, 0.08, 0), (0, 0, 0.15), (0, 0, -0.15), (0.12, 0, 0.15), (0.07, 0.08, 0), (-0.07, 0.08, -0.15)):
            pose = usual | dict(height=usual["height"] + up, lean=usual["lean"] + lean)
            if env.lab_robot == "tienkung":  # it cannot step, so it turns a little more or less
                pose["waist"] = usual["waist"] + 3 * back
            else:
                pose.update(x=usual["x"] - back * ahead[0], y=usual["y"] - back * ahead[1])
            try:
                env.body_joints(**pose)
            except ValueError:  # its legs cannot do that
                continue
            yield pose

    @property
    def planner_names(self):
        return list(self._arms()[0].user_joint_names)

    # ---- two hands ----
    def _across(self, env, side, axis):
        """Hand orientations, fingers mostly down, that close across a horizontal axis."""
        angle = np.arctan2(axis[1], axis[0])  # the fingers close along world y at phi = 0
        for tilt, q0 in zip((0, 20, 35), env._grasp_quats(side, (0, 20, 35))):
            for turn in (angle, angle + np.pi):
                yield t3d.quaternions.qmult(sk._qz((turn + np.pi / 2) % (2 * np.pi) - np.pi / 2), q0)

    def _both(self, env, paths, steps):
        """Both hands follow straight paths at once. paths: side -> (p, q) goals. None if an arm cannot follow."""
        cur = {s: self.planner.sim2mplib_mapping(env.robot.get_qpos()) for s in paths}
        start = {s: getattr(env.robot, f"{s}_ee_link").entity_pose for s in paths}
        base, n_left, out = env.hold_action[:env.controller.action_dim], len(env.left_arm_joint_indices), []
        for k in range(1, steps + 1):
            t, action = k / steps, base.copy()
            t = t * t * (3 - 2 * t)
            for s, (p, q) in paths.items():
                mask = getattr(self.planner, f"{s}_arm_planner_mask")
                q = np.asarray(q) if start[s].q @ q > 0 else -np.asarray(q)
                turn = start[s].q + t * (q - start[s].q)
                sol = self._track(env, s, start[s].p + t * (p - start[s].p), turn / np.linalg.norm(turn), cur[s])
                if sol is None or np.abs(sol - cur[s])[~mask].max() > 0.4:
                    return None
                cur[s] = sol
                action[slice(0, n_left) if s == "left" else slice(n_left + 1, -1)] = sol[~mask]
            out.append(action)
        return out

    def _hands_on(self, env, obj, offsets):
        """Reachable (p, q) per side to hold the object at offsets along its long axis."""
        frame = env._box_frame(obj)
        axis = frame.to_transformation_matrix()[:3, int(np.argmax(obj["size"][:2]))]
        axis = axis if axis[1] > 0 else -axis  # towards the robot's left
        out = {}
        for side, offset in offsets.items():
            for q in self._across(env, side, axis):
                low = max(0.0, 0.021 - obj["size"][2] / 2)  # flat things: keep the fingertips off the table
                p = frame.p + axis * offset + [0, 0, low] - t3d.quaternions.quat2mat(q)[:, 0] * sk.PAD
                if self._ik_ok(env, side, p, q) and self._ik_ok(env, side, p + [0, 0, sk.PRE_GRASP], q):
                    out[side] = (p, q)
                    break
            else:
                return None
        return out

    def _together(self, env, obj):
        """Take a long object by both ends, lift it level, carry it over and set it down."""
        self.stage = "home"
        if home := self._home(env):
            yield home
        self._set_obstacles(env)
        self._target_obstacle(False)
        half = max(obj["size"][:2]) / 2 - 0.09
        self.stage = "grasp IK"
        hands = self._hands_on(env, obj, dict(left=half, right=-half))
        if hands is None:
            return
        self.stage = "open"
        yield self._solve(env, "open_gripper", steps=sk.GRIP_STEPS, action_mode="both")
        up = np.array([0, 0, sk.PRE_GRASP])
        self.stage = "pre-grasp"
        traj = self._solve(env, "move_to_pose", **{f"{s}_pose": np.concatenate([p + up, q]) for s, (p, q) in hands.items()})
        if traj is None:
            return
        yield traj
        self.stage = "grasp"
        if (traj := self._both(env, hands, 20)) is None:
            return
        yield traj
        self.stage = "close"
        yield self._solve(env, "close_gripper", steps=sk.GRIP_STEPS, action_mode="both")
        d, frame = env.destination(self.goal), env._box_frame(obj)
        shift = d["frame"].p + [0, 0, d["size"][2] / 2 + obj["size"][2] / 2 + DROP_GAP] - frame.p
        lift = np.array([0, 0, 0.18])
        for self.stage, by, steps in (("lift", lift, 24), ("carry", lift + shift * [1, 1, 0], 40), ("lower", shift, 24)):
            if (traj := self._both(env, {s: (p + by, q) for s, (p, q) in hands.items()}, steps)) is None:
                return
            yield traj
        self.stage = "release"
        yield self._solve(env, "open_gripper", steps=sk.GRIP_STEPS, action_mode="both")
        self.stage = "back off"
        if (traj := self._both(env, {s: (p + shift + [0, 0, 0.12], q) for s, (p, q) in hands.items()}, 20)) is not None:
            yield traj
        self.stage = "settle"
        yield self._solve(env, "open_gripper", steps=sk.SETTLE_STEPS, action_mode="both")

    def _plan_pass(self, env, obj, giver):
        """How to take a long object by its near end so that the other hand can take it over in the middle: a dict, or None."""
        taker, s = ("right", 1) if giver == "left" else ("left", -1)
        end = max(obj["size"][:2]) / 2 - 0.035
        frame, table = env._box_frame(obj), env.tabletop_center_in_world
        along = frame.to_transformation_matrix()[:3, int(np.argmax(obj["size"][:2]))]
        along = along if along[1] > 0 else -along
        turn = sk._qz(np.pi / 2 - np.arctan2(along[1], along[0]))  # it is passed on lying along y
        level = np.array([0, 0, max(0.0, 0.021 - obj["size"][2] / 2)])
        for q in self._across(env, giver, along):
            p = frame.p + along * s * end + level - t3d.quaternions.quat2mat(q)[:, 0] * sk.PAD
            q_mid = t3d.quaternions.qmult(turn, q)
            for x, z, y in ((x, z, y) for y in (0.0, -s * 0.07, s * 0.07) for x, z in MEET):  # in the middle, or nearer one of the hands
                meet = np.array([table[0] + x, y, table[2] + z])
                mid = meet + t3d.quaternions.quat2mat(turn) @ (p - frame.p)
                if not self._ik_ok(env, giver, mid, q_mid):
                    continue
                takes = [(meet - [0, s * end, 0] - t3d.quaternions.quat2mat(q2)[:, 0] * sk.PAD, q2) for q2 in self._across(env, taker, np.array([0, 1, 0]))]
                if not any(self._ik_ok(env, taker, p2, q2) for p2, q2 in takes):
                    continue
                if folds := self._folds(env, giver, [(p + [0, 0, sk.PRE_GRASP], q), (p, q), (p + [0, 0, 0.14], q), (mid, q_mid)]):
                    return dict(giver=giver, taker=taker, s=s, end=end, p=p, q=q, mid=mid, q_mid=q_mid, folds=folds)
        return None

    def _hand_across(self, env, obj, how):
        """Bring the object to the middle, take it with the other hand and let go with the first. Stops early if it cannot."""
        giver, taker, s, end = how["giver"], how["taker"], how["s"], how["end"]
        grip = lambda method, side: self._solve(env, method, steps=sk.GRIP_STEPS, action_mode=side)  # noqa: E731
        self.folds = []
        self.stage = "bring to the middle"
        if (traj := self._both(env, {giver: (how["mid"], how["q_mid"])}, 40)) is None:
            return
        yield traj
        self.stage = "take over"
        if (take := self._hands_on(env, obj, {taker: -s * end})) is None:
            return
        p2, q2 = take[taker]
        if (traj := self._move(env, taker, p2 + [0, 0, sk.PRE_GRASP], q2)) is None:
            return
        yield traj
        if (traj := self._line(env, taker, p2, q2)) is None:
            return
        yield traj
        yield grip("close_gripper", taker)
        self.stage = "let go"
        yield grip("open_gripper", giver)
        hand = getattr(env.robot, f"{giver}_ee_link").entity_pose
        back = t3d.quaternions.quat2mat(hand.q)[:, 0] * -0.08
        for away in (back, [0, 0, 0.08], back * 0.6, [0, s * 0.10, 0.02], [0, s * 0.10, 0]):  # up, or out along the object
            if (traj := self._both(env, {giver: (hand.p + away, hand.q)}, 15)) is not None:
                break
        else:
            return
        yield traj
        self.stage = "handed over"

    def _pass_over(self, env, obj):
        """One hand takes a long object by its near end, the other takes it over in the air and puts it down on its own side."""
        grip = lambda how, side, steps=sk.GRIP_STEPS: self._solve(env, how, steps=steps, action_mode=side)  # noqa: E731
        self.stage = "home"
        if home := self._home(env):
            yield home
        self._set_obstacles(env)
        self._target_obstacle(False)
        self.stage = "grasp IK"
        if (how := self._plan_pass(env, obj, "left" if env._box_frame(obj).p[1] > 0 else "right")) is None:
            return
        giver, taker, p, q, self.folds = (how[k] for k in ("giver", "taker", "p", "q", "folds"))
        self.stage = "open"
        yield grip("open_gripper", "both")
        self.stage = "pre-grasp"
        if (traj := self._move(env, giver, p + [0, 0, sk.PRE_GRASP], q)) is None:
            return
        yield traj
        self.stage = "grasp"
        if (traj := self._line(env, giver, p, q)) is None:
            return
        yield traj
        self.stage = "close"
        yield grip("close_gripper", giver)
        self.folds = []
        self.stage = "lift"
        if (traj := self._both(env, {giver: (p + [0, 0, 0.14], q)}, 18)) is None:
            return
        yield traj
        yield from self._hand_across(env, obj, how)
        if self.stage != "handed over":
            return
        self.stage = "carry IK"
        d, hand = env.destination(self.goal), getattr(env.robot, f"{taker}_ee_link").entity_pose
        middle, held = d["frame"].p + [0, 0, d["size"][2] / 2 + obj["size"][2] / 2 + DROP_GAP], hand.p - env._box_frame(obj).p
        home = np.asarray(env.init_qpos, float)[getattr(env, f"{giver}_arm_joint_indices")]
        self.stage = "carry"
        for turn in (0, 20, -20, 40, -40, 65, -65, 90, -90):  # the object may turn on the way
            spin = sk._qz(np.deg2rad(turn))
            target, q_end = middle + t3d.quaternions.quat2mat(spin) @ held, t3d.quaternions.qmult(spin, hand.q)
            traj = self._both(env, {taker: (target + [0, 0, 0.12], q_end)}, 45)
            if traj is not None and self._ik_ok(env, taker, target, q_end):
                break
        else:
            return
        n_left = len(env.left_arm_joint_indices)
        part = slice(0, n_left) if giver == "left" else slice(n_left + 1, -1)
        for k, action in enumerate(traj, 1):  # the free hand goes home meanwhile
            action[part] += (home - action[part]) * k / len(traj)
        yield traj
        self.stage = "lower"
        if (traj := self._line(env, taker, target, q_end)) is None:
            return
        yield traj
        self.stage = "release"
        yield grip("open_gripper", taker)
        self.stage = "back off"
        if (traj := self._line(env, taker, target + [0, 0, 0.12], q_end)) is not None:
            yield traj
        self.stage = "settle"
        yield grip("open_gripper", taker, sk.SETTLE_STEPS)

    def _drop_pose(self, env, side, obj, q, hand):
        built = hasattr(env.robot, "grippers")
        if built and self.stage == "grasp IK":
            a = t3d.quaternions.quat2mat(q)[:, 0]
            self.folds = self._folds(env, side, [(hand - a * sk.PRE_GRASP, q), (hand, q), (hand + [0, 0, sk.LIFT], q)], free=(1, 2))
            if not self.folds:
                return None
        if env.body is not None:
            if self.stage == "grasp IK" and self.ride:
                return hand, q  # the body moves before the drop: that pose is checked when it gets there
            if self.stage == "carry IK" and self.there is None and self.dropping:  # planned before the ride, and now there
                above, q2, fold = self.dropping
                self.dropping, self.folds = None, [fold]
                return above, q2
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
        if built and self.there:
            q = t3d.quaternions.qmult(self.there[1], q)  # the hand turns with the body
        rot = d["frame"].to_transformation_matrix()[:2, :2]
        inside = [] if not d["open"] else [
            (f.p[:2], np.linalg.norm(it["size"][:2]) / 2, f.p[2] + it["size"][2] / 2)
            for it in env.items if it is not obj and it["kind"] == "object" and not env.is_hidden(it)
            for f in [env._box_frame(it)] if (np.abs(rot.T @ (f.p[:2] - center[:2])) < half[:2]).all()]
        reach = np.linalg.norm(obj["size"][:2]) / 2
        turns = self.rng.permutation(np.deg2rad([0, 15, -15, 30, -30, 45, -45, 60, -60, 90, -90]))
        if max(obj["size"][:2]) >= PASS_OVER:  # long things stay the way they lie, or the next hand-over has no grasp
            turns = sorted(turns, key=abs)
        elif built and not d["open"]:  # open the fingers away from what stands next to the spot
            others = [env._box_frame(it).p[:2] - center[:2] for it in env.items if it is not obj and it["kind"] == "object" and not env.is_hidden(it)]
            def crowded(turn):
                y = t3d.quaternions.quat2mat(t3d.quaternions.qmult(sk._qz(turn), q))[:2, 1]
                y = y / np.linalg.norm(y)
                return sum(abs(v @ y) < max(env.max_open) + 0.07 and abs(v @ [-y[1], y[0]]) < 0.05 for v in others)
            turns = sorted(turns, key=crowded)
        # first the poses from which the hand can also go straight up again afterwards
        for leave, turn in ((leave, turn) for leave in ((True, False) if built and self.stage == "carry IK" else (True,)) for turn in turns):
            q2 = t3d.quaternions.qmult(sk._qz(turn), q)
            spots = center[:2] + self.rng.uniform(-room, room, (12 if inside else 4 if room.any() else 1, 2)) @ rot.T
            if inside:  # the freest spots first, and over whatever is already there
                spots = sorted(spots, key=lambda s: -min(np.linalg.norm(s - p) - r for p, r, _ in inside))[:4]
            for spot in spots:
                over = max([top] + [t + DROP_GAP for p, r, t in inside if np.linalg.norm(spot - p) < 0.7 * (r + reach)])
                above = np.array([*spot, over + sk.CLEAR]) + t3d.quaternions.quat2mat(q2) @ offset
                low = above - [0, 0, sk.CLEAR - sk.RELEASE]
                if built and self.stage == "carry IK":
                    if folds := self._folds(env, side, [(above, q2), (low, q2), *([(above + [0, 0, 0.08], q2)] if leave else [])]):
                        self.folds = folds
                        return above, q2
                elif self._ik_ok(env, side, above, q2) and self._ik_ok(env, side, low, q2):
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
