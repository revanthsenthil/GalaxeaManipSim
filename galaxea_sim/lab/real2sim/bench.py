"""A simulated copy of the lab's YAM table: camera poses, block positions and fingers as fitted from the December recordings.

It runs at the recordings' 30 Hz. The recorded numbers go in unchanged: 6 left joints, left gripper, 6 right joints, right gripper."""
import json

import numpy as np
import sapien
from scipy.spatial.transform import Rotation

from galaxea_sim.lab import visuals
from galaxea_sim.lab.env import LabEnv
from galaxea_sim.lab.physics import PhysicsConfig, set_mass

HZ, BLOCK, W, H = 30, 0.04, 640, 480
STROKE = 0.048                                                  # m each finger opens at gripper value 1
OPTICAL = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)  # SAPIEN camera axes (x ahead) -> picture axes (z ahead)
ORANGE, GREEN = (0.86, 0.12, 0.02), (0.0, 0.22, 0.09)


def camera_pose(m):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = np.array(m["R"]) @ OPTICAL, m["t"]
    return sapien.Pose(t)


class YamBench:
    def __init__(self, calib, quality="fast", plate=None, drives=None, friction=1.0, block_mass=0.03, grip_force=20.0, right_y=None):
        self.calib = c = calib if isinstance(calib, dict) else json.load(open(calib))
        self.env = env = LabEnv(dict(name="yam_table", robot="yam_real", table="white"), quality=quality,
                                physics=PhysicsConfig(finger_friction=friction, grip_force=grip_force))
        rows = json.load(open(drives)) if isinstance(drives, str) else drives  # drives.py: how the real arm lags its commands
        both = lambda k, default: np.array([r[k] for r in rows] * 2 if rows else [default] * 12, float)  # noqa: E731
        self.lag, self.sag, self.slope, self.delay = both("lag", 1), both("sag", 0), both("sag_per_rad", 0), both("delay", 0).astype(int)
        for i in env._arm_joints:
            env.active_joints[i].set_drive_property(1e5, 4e3, force_limit=1e3, mode="force")
        self.top = c["table"]
        shift = sapien.Pose([0, 0, self.top - env.table_height])
        for e in list(env._scene.entities):
            if e.name == "table":
                e.set_pose(shift * e.pose)
            elif e.name in ("table_visual", "wall", "floor"):
                env._scene.remove_entity(e)
        self._room()
        self.blocks = {n: self._block(n, col, block_mass, friction) for n, col in (("orange", ORANGE), ("green", GREEN))}
        self.cameras = {"top": self._camera(c["room"]["f"]), "left": self._camera(c["hand"]["f"]), "right": self._camera(c["hand"]["f"])}
        self.cameras["top"].entity.set_pose(camera_pose(c["room"]))
        self.plate, self.shade = plate, None
        self.li, self.ri = list(env.left_arm_joint_indices), list(env.right_arm_joint_indices)

    # ---- the room ----
    def _room(self):
        m = lambda rgb, r=0.85: visuals.material(rgb, r, 0.0, 0.15)  # noqa: E731
        box = lambda size, at, rgb: (sapien.render.RenderShapeBox(np.array(size) / 2, m(rgb)), sapien.Pose(at))  # noqa: E731
        z = self.top
        visuals.add_visual(self.env._scene, [
            box([1.30, 2.2, 0.04], [0.45, 0, z - 0.02], (0.24, 0.29, 0.285)),       # grey-green tabletop
            box([0.60, 1.5, 0.05], [1.35, 0.15, z + 0.025], (0.045, 0.045, 0.04)),   # the stack of foam mats behind it
            box([0.02, 4.0, 2.4], [1.75, 0, z + 0.9], (0.62, 0.60, 0.63)),          # wall
            box([1.6, 0.02, 1.6], [1.1, -0.78, z + 0.6], (0.012, 0.016, 0.014)),      # dark curtain on the right
        ], name="real_room")

    def _block(self, name, color, mass, friction):
        s = self.env._scene
        b = s.create_actor_builder()
        b.set_physx_body_type("dynamic")
        b.add_box_collision(half_size=[BLOCK / 2] * 3, material=s.create_physical_material(friction * 0.6, friction * 0.6, 0.0))
        b.add_box_visual(half_size=[BLOCK / 2] * 3, material=visuals.material(color, 0.8, 0.0, 0.2))
        actor = b.build(name=f"{name}_block")
        set_mass(actor, mass)
        for shape in self.env._body(dict(actor=actor)).get_collision_shapes():
            shape.set_patch_radius(0.008)
            shape.set_min_patch_radius(0.004)
        return actor

    def _camera(self, f):
        k = sapien.render.RenderCameraComponent(W, H)
        k.set_perspective_parameters(0.01, 100, f, f, W / 2, H / 2, 0)
        e = sapien.Entity()
        e.add_component(k)
        self.env._scene.add_entity(e)
        return k

    # ---- state ----
    def full_qpos(self, state):
        q = np.array(self.env.robot.get_qpos(), float)
        q[self.li], q[self.ri] = state[:6], state[7:13]
        for (idx, signs), g in zip(self.env._fingers, (state[6], state[13])):
            for i, s in zip(idx, signs):
                q[i] = np.clip(g, 0, 1) * STROKE * s
        return q

    def pose_robot(self, state):
        """Put the arms exactly where a recording says they were."""
        r = self.env.robot.robot
        r.set_qpos(self.full_qpos(state))
        r.set_qvel(np.zeros(len(self.env.active_joint_names)))
        self.arm = np.r_[state[:6], state[7:13]].astype(float)  # where the lagging arm should be now
        self.past = None
        for i, q in zip(self.li + self.ri, [*state[:6], *state[7:13]]):
            self.env.active_joints[i].set_drive_target(q)

    def place(self, name, x, y, yaw=0.0, z=None):
        a = self.blocks[name]
        a.set_pose(sapien.Pose([x, y, (self.top if z is None else z) + BLOCK / 2 + 5e-4], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
        body = self.env._body(dict(actor=a))
        body.set_linear_velocity([0, 0, 0])
        body.set_angular_velocity([0, 0, 0])

    def reset(self, state, orange, green, yaw=0.0, green_yaw=None):
        self.pose_robot(state)
        self.place("orange", *orange, yaw)
        self.place("green", *green, self.calib["green_yaw"] if green_yaw is None else green_yaw)

    @property
    def state(self):
        q = self.env.robot.get_qpos()
        g = [np.clip(np.mean([q[i] * s for i, s in zip(idx, signs)]) / STROKE, 0, 1) for idx, signs in self.env._fingers]
        return np.array([*q[self.li], g[0], *q[self.ri], g[1]], np.float32)

    def step(self, action):
        """One 30 Hz step towards these joint targets."""
        env, n = self.env, self.env.physics.physics_hz // HZ
        action, arm = np.array(action, float), self.li + self.ri
        u = np.r_[action[:6], action[7:13]]
        self.past = [u] * 8 if self.past is None else [u, *self.past[:7]]
        u = np.array([self.past[d][j] for j, d in enumerate(self.delay)])
        a, b = self.arm, self.arm + self.lag * (u * (1 + self.slope) + self.sag - self.arm)
        self.arm = b
        for k in range(1, n + 1):
            for i, x, v in zip(arm, a + (b - a) * k / n, (b - a) * HZ):
                env.active_joints[i].set_drive_target(x)
                env.active_joints[i].set_drive_velocity_target(v)
            env._drive_fingers(np.clip([action[6], action[13]], 0, 1) * STROKE)
            env.robot.set_qf(env.robot.compute_passive_force(gravity=True, coriolis_and_centrifugal=True))
            env._scene.step()

    def block(self, name):
        return self.blocks[name].get_pose()

    @property
    def stacked(self):
        """The orange block rests on the green one: 4 cm higher and over it, green still on the table, and let go."""
        o, g = self.block("orange").p, self.block("green").p
        return bool(abs(o[2] - g[2] - BLOCK) < 0.008 and np.linalg.norm(o[:2] - g[:2]) < 0.025 and g[2] < self.top + 0.03 and self.state[6] > 0.5)

    # ---- pictures ----
    def look(self, real_background=False):
        """dict of 640 x 480 pictures. real_background: put the simulated arm, blocks and their shadows over a real photo of the
        empty table (as SIMPLER does). Only the room camera stands still, so only it can use one."""
        for side, link in (("left", self.env.robot.left_ee_link), ("right", self.env.robot.right_ee_link)):
            self.cameras[side].entity.set_pose(link.entity_pose * camera_pose(self.calib["hand"]))
        self.env._scene.update_render()
        out = {}
        for n, k in self.cameras.items():
            k.take_picture()
            out[n] = (np.clip(k.get_picture("Color")[..., :3], 0, 1) * 255).astype(np.uint8)
        if real_background and self.plate is not None:
            seg = self.cameras["top"].get_picture("Segmentation")[..., 1]
            front = np.isin(seg, self._front())
            lum = out["top"].astype(float).mean(-1)
            if self.shade is None:
                self.shade = np.where(front, np.nan, lum)
                self.shade = np.where(np.isfinite(self.shade), self.shade, np.nanmedian(self.shade))
            dark = np.clip(lum / np.maximum(self.shade, 1), 0.55, 1.0)[..., None]
            mask = front[..., None].astype(float)
            out["top"] = (out["top"] * mask + self.plate * dark * (1 - mask)).astype(np.uint8)
        return out

    def _front(self):
        """Ids of what stands in front of the photo: the left arm and the blocks. The right arm never moved, so it stays in the photo."""
        if not hasattr(self, "_ids"):
            side = self.env.robot.link_side
            self._ids = [l.entity.per_scene_id for l in self.env.robot.links if side.get(l.name) == 1] + [a.per_scene_id for a in self.blocks.values()]
        return self._ids

    def on_table(self, u, v, height=BLOCK / 2):
        """Where a pixel of the room camera meets the plane `height` above the table."""
        r = self.calib["room"]
        d = np.array(r["R"]) @ [(u - W / 2) / r["f"], (v - H / 2) / r["f"], 1]
        t = np.array(r["t"])
        return (t + d * (self.top + height - t[2]) / d[2])[:2]


def yaw_of(pose):
    return Rotation.from_quat(np.roll(pose.q, -1)).as_euler("zyx")[0]
