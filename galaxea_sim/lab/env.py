"""LabEnv: a table you can put anything on. Extends KittingEnv, so its scripted planner, data format and exact restore
work on any scene, not just the planned kitting layouts."""
import copy
from dataclasses import replace
from xml.etree import ElementTree

import numpy as np
import sapien
import transforms3d as t3d

from galaxea_sim import ASSETS_DIR
from galaxea_sim.envs.robotwin import R1LITE_INIT_QPOS, R1PRO_KITTING_INIT_QPOS
from galaxea_sim.envs.robotwin.kitting import INSIDE_MARGIN, MODELS_DIR, TILTS, Y_UP_TO_Z_UP, KittingEnv, model_box
from galaxea_sim.robots.r1_lite import R1LiteRobot
from galaxea_sim.robots.r1_pro import R1ProRobot
from galaxea_sim.utils.sapien_utils import add_mounted_camera_to_scene, get_link_by_name

from . import catalog, visuals
from .physics import PhysicsConfig, set_mass
from .robots import SPECS, look_at, robot_class
from .scene import load_scene

CONTROL_HZ = 15
SETTLE_S = 1.0
HIDDEN_Z = -2.0     # removed objects are parked below the floor, so every step of an episode has the same object list
SPOT_SIZE = 0.09    # m, how exactly an object must be put on a spot of the table: its center within this square
SLOT_SIZE = 0.07    # m, a slot's square
GRIPPER_OPEN = 0.05  # m each finger of the R1 grippers opens
# Color camera intrinsics read from the real R1 Lite (~/rll/r1lite-sim/r1lite_profile.json): width, height, fx, fy, cx, cy
R1LITE_CAMERAS = dict(
    head=("head_camera", "camera_head_left_link", 1280, 720, 530.890285, 530.587588, 645.731833, 358.752146),
    left_hand=("left_wrist_camera", "left_D405_link", 640, 360, 326.144989, 325.696625, 320.63562, 178.888351),
    right_hand=("right_wrist_camera", "right_D405_link", 640, 360, 325.946777, 325.566559, 320.854034, 179.985992))


class CalibratedR1Lite(R1LiteRobot):
    """R1 Lite with the real cameras' resolution and intrinsics. Their mounting poses are still the URDF's."""

    def _add_sensors(self):
        for name, (attribute, link, w, h, fx, fy, cx, cy) in R1LITE_CAMERAS.items():
            camera = add_mounted_camera_to_scene(
                scene=self._scene, mount=get_link_by_name(self.links, link).entity, name=name, width=w, height=h,
                local_pose=sapien.Pose(q=[0.5, 0.5, -0.5, 0.5]))
            camera.set_perspective_parameters(0.01, 100.0, fx, fy, cx, cy, 0.0)
            setattr(self, attribute, camera)


GALAXEA = dict(r1lite=(CalibratedR1Lite, R1LITE_INIT_QPOS), r1pro=(R1ProRobot, R1PRO_KITTING_INIT_QPOS))


class LabEnv(KittingEnv):
    def __init__(self, scene="empty", quality="high", physics=None, init_qpos=None, robot=None):
        self.scene_spec = load_scene(scene)
        if robot:
            self.scene_spec["robot"] = robot
        self.lab_robot, self.quality, self.physics = self.scene_spec["robot"], quality, physics or PhysicsConfig()
        if self.physics.physics_hz % CONTROL_HZ:
            raise ValueError(f"physics_hz must be a multiple of {CONTROL_HZ}")
        spec = SPECS[self.lab_robot]
        self.spec = replace(spec, body={**spec.body, **(self.scene_spec["stand"] if spec.body else {})})
        self.embodiment, self.arm_sides, self.obstacle_x = self.spec.embodiment, self.spec.sides, self.spec.obstacle_x
        kind, qpos = GALAXEA[self.lab_robot] if self.lab_robot in GALAXEA else (robot_class(self.spec), None)
        self.goals, self._target_qpos = [], None
        self.physics.install()
        visuals.install_quality(quality)
        qpos = qpos if init_qpos is None else init_qpos
        super().__init__(kind, dict(init_qpos=None if qpos is None else list(qpos)),
                         control_freq=CONTROL_HZ, timestep=1.0 / self.physics.physics_hz, headless=True, obs_mode="state")
        self._setup_drives()
        visuals.restyle_robot(self.robot.links)
        self.reset()

    # ---- fixed parts of the scene ----
    @property
    def table_height(self):
        return super().table_height if self.lab_robot in GALAXEA else self.spec.table[1]

    @property
    def tabletop_center_x(self):
        return super().tabletop_center_x if self.lab_robot in GALAXEA else self.spec.table[0]

    def _build_world(self):
        self._scene.add_ground(0, render=False)
        self._setup_table()
        cx, _, _ = self.tabletop_center_in_world
        up, wall = sapien.Pose(), sapien.Pose(q=[0.5, -0.5, -0.5, 0.5])  # a wall faces the robot (-x)
        visuals.add_visual(self._scene, [(visuals.plane_mesh(4, 4, visuals.surface("floor"), (1.6, 1.6)), up)], name="floor")
        visuals.add_visual(self._scene, [
            (visuals.plane_mesh(4, 1.6, visuals.surface("wall"), (1.2, 1.2)), sapien.Pose([cx + 1.3, 0, 1.6]) * wall),
            (sapien.render.RenderShapeBox([0.01, 4, 0.05], visuals.material((0.75, 0.75, 0.74), 0.5)),
             sapien.Pose([cx + 1.29, 0, 0.05]))], name="wall")

    def _setup_table(self):
        center = self.tabletop_center_in_world = np.array([self.tabletop_center_x, 0, self.table_height])
        w, l, h, t = self.table_width, self.table_length, self.table_height, 0.03
        builder = self._scene.create_actor_builder()
        builder.set_physx_body_type("static")
        builder.add_box_collision(sapien.Pose([0, 0, -t]), [w / 2, l / 2, t],
                                  material=self._scene.create_physical_material(0.6, 0.6, 0.05))
        self.table = builder.build(name="table")
        self.table.set_pose(sapien.Pose(center))
        kind = self.scene_spec["table"]
        quarter = sapien.Pose(q=[0.7071068, 0, 0, 0.7071068])  # run the wood grain along the table's long side
        edge = visuals.material(dict(oak=(0.45, 0.30, 0.17), walnut=(0.13, 0.08, 0.05), white=(0.7, 0.7, 0.68),
                                     black=(0.04, 0.04, 0.04))[kind], 0.5)
        steel = visuals.material((0.50, 0.51, 0.53), 0.32, 1.0)
        shapes = [(visuals.plane_mesh(l / 2, w / 2, visuals.surface(kind), (1.2, 0.7) if kind in ("oak", "walnut") else (0.6, 0.6)), quarter),
                  (sapien.render.RenderShapeBox([w / 2, l / 2, t - 0.0005], edge), sapien.Pose([0, 0, -t - 0.0005]))]
        for sx in (-1, 1):
            shapes.append((sapien.render.RenderShapeBox([0.018, l / 2 - 0.08, 0.03], steel), sapien.Pose([sx * (w / 2 - 0.05), 0, -2 * t - 0.03])))
            for sy in (-1, 1):
                shapes.append((sapien.render.RenderShapeBox([0.02, 0.02, h / 2 - t], steel),
                               sapien.Pose([sx * (w / 2 - 0.05), sy * (l / 2 - 0.06), -h / 2 - t])))
        visuals.add_visual(self._scene, shapes, sapien.Pose(center), "table_visual")

    def _add_light(self):
        visuals.add_lights(self._scene, self.tabletop_center_in_world, self.quality)

    def _add_scene_camera(self):
        c = self.tabletop_center_in_world
        eye, look, fov = self.scene_spec["view"] or self.spec.view
        self.default_camera = self._scene.add_camera("scene", 1280, 720, np.deg2rad(fov), 0.05, 100)
        self.default_camera.entity.set_pose(look_at(c + eye, c + look))

    # ---- robot drives ----
    @property
    def decimation(self):
        return self.physics.physics_hz // CONTROL_HZ

    def _setup_drives(self):
        p = self.physics
        urdf = ElementTree.parse(ASSETS_DIR / self.robot.urdf_path)  # SAPIEN's loader drops the effort limits
        effort = {j.get("name"): float(j.find("limit").get("effort")) for j in urdf.iter("joint") if j.find("limit") is not None}
        self._arm_joints = list(self.left_arm_joint_indices) + list(self.right_arm_joint_indices)
        for i in self._arm_joints:
            joint = self.active_joints[i]
            limit = effort[joint.name] if p.arm_effort_limits else 1e6
            joint.set_drive_property(p.arm_stiffness, p.arm_damping, force_limit=limit, mode="force")
        for i in self.torso_joint_indices:  # the torso is held still, not simulated
            self.active_joints[i].set_drive_property(1e7, 1e5, force_limit=1e6, mode="force")
        self._fingers = [(idx, self.robot.gripper_finger_sign) for idx in (self.left_gripper_joint_indices, self.right_gripper_joint_indices)]
        limits = getattr(self.robot, "max_open", {})
        self.max_open = [limits.get(s, GRIPPER_OPEN if s in self.arm_sides else 0.0) for s in ("left", "right")]
        self.max_grip_width = min(0.09, 2 * max(self.max_open) - 0.006)
        self._bars = []  # (finger joint, bar joint, openings, bar positions): the moving parts of a gripper's linkage
        for finger in [f for g in getattr(self.robot, "grippers", {}).values() for f in g["fingers"]]:
            for bar, positions in finger["follow"].items():
                i = self.active_joint_names.index(bar)
                slides = bar.endswith("0")
                self.active_joints[i].set_drive_property(5e4 if slides else 20.0, 2e2 if slides else 0.2, force_limit=1e4, mode="force")
                self._bars.append((self.active_joint_names.index(finger["joint"]), i, finger["opening"], positions))
        for idx, _ in self._fingers:
            for i in idx:
                self.active_joints[i].set_drive_property(p.grip_stiffness, p.grip_damping, force_limit=1e3, mode="force")
        # An arm's covers overlap at its joints, so an arm touches neither itself nor its own trunk. The two arms do touch
        # each other. (The planner still keeps an arm away from the trunk.)
        for link in self.robot.links if self.lab_robot not in GALAXEA else ():
            bits = self.robot.link_side.get(link.name, 3) << 20
            body = link.entity.find_component_by_type(sapien.physx.PhysxArticulationLinkComponent)
            for shape in body.get_collision_shapes():
                g = shape.get_collision_groups()
                rolls = link.name.startswith("wheel")  # the base joints carry the robot: wheels must not grip the floor
                shape.set_collision_groups([0, 0, 0, 0] if rolls else [g[0], g[1], g[2] | bits, g[3]])
        rubber = self._scene.create_physical_material(p.finger_friction, p.finger_friction, 0.0)
        for link in self.robot.touch_links:
            body = link.entity.find_component_by_type(sapien.physx.PhysxArticulationLinkComponent)
            for shape in body.get_collision_shapes():
                shape.set_physical_material(rubber)

    def _drive_fingers(self, commands):
        """The two fingers are geared together on the real gripper. Aim both at the same opening, no further from their
        average than the force limit allows, so they stay centered and never press harder than grip_force."""
        reach = self.physics.grip_force / self.physics.grip_stiffness
        qpos = self.robot.get_qpos()
        for (idx, signs), command in zip(self._fingers, commands):
            if not len(idx):
                continue
            opening = np.mean([qpos[i] * s for i, s in zip(idx, signs)])
            target = opening + np.clip(command - opening, -reach, reach)
            for i, s in zip(idx, signs):
                self.active_joints[i].set_drive_target(target * s)
        for finger, bar, openings, positions in self._bars:
            self.active_joints[bar].set_drive_target(np.interp(qpos[finger], openings, positions))

    def _init_buffers(self):
        super()._init_buffers()
        self.body_cmd = np.asarray(self.init_qpos, float)[self.torso_joint_indices]
        self.body_pose = dict(self.body.home) if self.body else {}

    def _sync_targets(self):
        """Start the next step's joint interpolation from the current commands."""
        self._target_qpos = np.array(self.init_qpos, float)
        self._target_qpos[self.torso_joint_indices] = self.body_cmd
        self._target_qpos[self.left_arm_joint_indices] = self.left_arm_joint_position_cmd
        self._target_qpos[self.right_arm_joint_indices] = self.right_arm_joint_position_cmd

    def _hold_here(self):
        """Command the pose the robot is in now."""
        qpos = self.robot.get_qpos()
        self.left_arm_joint_position_cmd = qpos[self.left_arm_joint_indices].astype(float)
        self.right_arm_joint_position_cmd = qpos[self.right_arm_joint_indices].astype(float)
        self.body_cmd = np.asarray(self.init_qpos, float)[self.torso_joint_indices]
        grips = [float(qpos[idx[0]] * signs[0]) if len(idx) else 0.0 for idx, signs in self._fingers]
        self.left_arm_gripper_position_cmd, self.right_arm_gripper_position_cmd = self.last_gripper_cmd = grips
        self._sync_targets()
        for joint, target in zip(self.active_joints, self._target_qpos):
            joint.set_drive_target(target)

    def advance(self, seconds):
        """Run physics with the robot holding its last command."""
        for _ in range(int(round(seconds * self.physics.physics_hz))):
            self._drive_fingers(self.last_gripper_cmd)
            self.robot.set_qf(self.robot.compute_passive_force(gravity=True, coriolis_and_centrifugal=True))
            self._scene.step()
        self._contacts_valid = True

    @property
    def hold_action(self):
        """The action that keeps everything where it was last told to be."""
        return np.concatenate([self.left_arm_joint_position_cmd, [self.last_gripper_cmd[0]], self.right_arm_joint_position_cmd,
                               [self.last_gripper_cmd[1]]])

    def body_joints(self, **pose):
        """Body command for a body pose (see robots.Body): append it to an action, or pass it to step as part of one."""
        if self.body is None:
            raise ValueError(f"the {self.spec.label}'s body does not move here")
        at = self.body.joints(**{k: v for k, v in pose.items() if k in self.body.fields})
        return np.array([at.get(self.active_joint_names[i], self.init_qpos[i]) for i in self.torso_joint_indices])

    @property
    def body(self):
        return getattr(self.robot, "body", None)

    def step(self, action):
        action, n = np.asarray(action, float), self.controller.action_dim
        if len(action) not in (n, n + len(self.body_cmd)):
            raise ValueError(f"the {self.lab_robot} takes {n} numbers (or {n + len(self.body_cmd)} with its body), not {len(action)}")
        if not np.isfinite(action).all():
            raise ValueError("action has NaN or infinite values")
        if len(action) > n:
            self.body_cmd = action[n:].copy()
        left, left_grip, right, right_grip = self.controller.get_control_signal(action[:n])
        left_grip, right_grip = np.clip([left_grip, right_grip], 0, self.max_open)
        start = self._target_qpos.copy()
        self.left_arm_joint_position_cmd, self.right_arm_joint_position_cmd = left, right
        self.left_arm_gripper_position_cmd, self.right_arm_gripper_position_cmd = float(left_grip), float(right_grip)
        self.last_gripper_cmd = [float(left_grip), float(right_grip)]
        self._sync_targets()
        n = self.decimation
        moving = [*self._arm_joints, *(i for i in self.torso_joint_indices if self._target_qpos[i] != start[i])]
        for i in moving:  # tell the drive the speed too, or its damping makes it trail the command
            self.active_joints[i].set_drive_velocity_target((self._target_qpos[i] - start[i]) * CONTROL_HZ)
        for k in range(1, n + 1):
            for i in moving:  # the command is reached at the end of the control step, without a jump
                self.active_joints[i].set_drive_target(start[i] + (self._target_qpos[i] - start[i]) * k / n)
            self._drive_fingers(self.last_gripper_cmd)
            self.robot.set_qf(self.robot.compute_passive_force(gravity=True, coriolis_and_centrifugal=True))
            self._scene.step()
        for i in moving:
            self.active_joints[i].set_drive_velocity_target(0.0)
        self._contacts_valid = True
        self._scene.update_render()
        info = self._get_info()
        return self._get_obs(), float(info["success"]), info["success"], False, info

    # ---- objects ----
    def add_object(self, object_id, x, y, yaw=0.0, name=None, text=None, fixed=False, z=None, at=0.0):
        """Stand a catalog object on the table at (x, y) metres from the robot base, yaw in degrees. fixed: taped down.
        z: height of what it stands on, 0 for the floor. at: how far a drawer is open (m) or a knob is turned (deg). Returns its item."""
        spec = copy.deepcopy(catalog.get(object_id))
        if text is not None:
            spec.text = text
        name = name or spec.name
        taken, base, n = {it["name"] for it in self.items}, name, 2
        while name in taken:
            name, n = f"{base} {n}", n + 1
        item = self._build_item(spec, name, fixed)
        if at:
            item["at"] = np.deg2rad(at) if item["joint"]["kind"] == "turn" else at
        self._place(item, x, y, np.deg2rad(yaw))
        if z is not None:
            self._raise(item, z - self.table_top_z)
        self._contacts_valid = False
        self._scene.update_render()
        return item

    def remove_object(self, name):
        item = self.find(name)
        self._drop_actors(item)
        self.items.remove(item)
        self.goals = [g for g in self.goals if item["key"] not in (g["object"], g["dest"])]
        self._contacts_valid = False
        self._scene.update_render()

    def move_object(self, name, x, y, yaw=None):
        item = self.find(name)
        if "joint" in item and not self.is_hidden(item):
            item["at"] = self.joint_at(item)
        if yaw is None:
            rot = (item["anchor"] if "joint" in item else self._box_frame(item)).to_transformation_matrix()
            yaw = np.rad2deg(np.arctan2(rot[1, 0], rot[0, 0]))
        self._place(item, x, y, np.deg2rad(yaw))
        self._stop(item)
        self._scene.update_render()

    def hide_object(self, name):
        """Take an object out of the scene but keep it in the recorded object list."""
        item = self.find(name)
        if "joint" in item and not self.is_hidden(item):
            item["at"] = self.joint_at(item)
        item["actor"].set_pose(sapien.Pose([3.0 + 0.5 * self.items.index(item), 0, HIDDEN_Z]))
        self._show_shell(item)
        self._stop(item)
        self._scene.update_render()

    def find(self, name):
        for it in self.items:
            if name in (it["name"], it["key"]):
                return it
        raise KeyError(f"no '{name}' in the scene. It has: {', '.join(it['name'] for it in self.items) or 'nothing'}")

    def is_hidden(self, item):
        return item["actor"].get_pose().p[2] < -1

    # ---- jointed things: a drawer that slides out of its cabinet, a knob that turns on its base ----
    # The moving part is an ordinary dynamic actor that a joint ties to the world, so its pose is recorded and restored like any other.
    def _place(self, item, x, y, yaw=0.0):
        if "joint" not in item:
            return super()._place(item, x, y, yaw)
        self._anchor(item, sapien.Pose([x, y, self.table_top_z], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
        item["actor"].set_pose(item["anchor"] * self._joint_pose(item, item["at"]))
        self._show_shell(item)

    def _raise(self, item, by):
        p = item["actor"].get_pose()
        if "joint" in item:
            a = item["anchor"]
            self._anchor(item, sapien.Pose(a.p + [0, 0, by], a.q))
        item["actor"].set_pose(sapien.Pose(p.p + [0, 0, by], p.q))
        self._show_shell(item)

    @staticmethod
    def _joint_pose(item, at):
        """The moving part's pose from its anchor, at m out or turned by at rad."""
        if item["joint"]["kind"] == "slide":
            return sapien.Pose([-at, 0, 0])
        return sapien.Pose(q=[np.cos(at / 2), 0, 0, np.sin(at / 2)])

    def _anchor(self, item, pose):
        """Tie a jointed part to the world here. Friction is a brake of limited force: it holds the part still when nobody moves it."""
        joint, entity = item["joint"], item["actor"]
        brake = joint["friction"] / self.physics.physics_hz  # SAPIEN takes a drive's limit as an impulse per physics step
        if item.get("drive") is not None:
            entity.remove_component(item["drive"])
        axis = sapien.Pose() if joint["kind"] == "slide" else sapien.Pose(q=[0.7071068, 0, -0.7071068, 0])  # the joint's x: back into the cabinet, or up
        drive = self._scene.create_drive(None, pose * axis, entity, axis)
        for lock in (drive.set_limit_y, drive.set_limit_z):
            lock(0, 0)
        drive.set_limit_cone(0, 0)
        drive.set_drive_property_swing(1e4, 1e2, 1e6, "force")  # the limit alone lets it lean by up to 12 deg
        if joint["kind"] == "slide":
            drive.set_limit_x(-joint["high"], -joint["low"])
            drive.set_limit_twist(0, 0)
            drive.set_drive_property_x(0, 4000.0, brake, "force")
        else:
            drive.set_limit_x(0, 0)
            drive.set_limit_twist(joint["low"], joint["high"])
            drive.set_drive_property_twist(0, 20.0, brake, "force")
        item["drive"], item["anchor"] = drive, pose

    def joint_at(self, item):
        """How far a drawer is out (m), or how far a knob is turned from its mark (rad, to the left)."""
        rel = item["anchor"].inv() * item["actor"].get_pose()
        return float(-rel.p[0]) if item["joint"]["kind"] == "slide" else float((2 * np.arctan2(rel.q[3], rel.q[0]) + np.pi) % (2 * np.pi) - np.pi)

    def _show_shell(self, item):
        if "shell" in item:
            hidden = self.is_hidden(item)
            item["shell"]["actor"].set_pose(sapien.Pose(item["actor"].get_pose().p + [0, 0.5, 0]) if hidden else item["anchor"])

    def _drop_actors(self, item):
        self._scene.remove_actor(item["actor"])  # its joint goes with it
        if "shell" in item:
            self._scene.remove_actor(item["shell"]["actor"])

    def solids(self, item):
        """Everything of an item that is in the way: itself, and for a jointed one also its handle and what stands still around it."""
        return [item, *(item[k] for k in ("handle", "shell") if k in item)]

    @property
    def objects(self):
        """What can be picked up, and then the handles, which can be held too."""
        return [*super().objects, *(it["handle"] for it in self.items if "handle" in it)]

    @staticmethod
    def _body(item):
        return item["actor"].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)

    def _stop(self, item):
        self._body(item).set_kinematic(item["fixed"] or self.is_hidden(item))  # the ground would push a loose one back up
        self._set_velocity(item, np.zeros(6))

    def _set_velocity(self, item, velocity):
        body = self._body(item)
        if not body.get_kinematic():
            body.set_linear_velocity(velocity[:3])
            body.set_angular_velocity(velocity[3:])
            body.wake_up()

    def _build_item(self, spec, name, fixed=False):
        key, n = catalog.slug(name), 2
        while key in {it["key"] for it in self.items}:
            key, n = f"{catalog.slug(name)}_{n}", n + 1
        builder = self._scene.create_actor_builder()
        builder.set_physx_body_type("dynamic")
        touch = self._scene.create_physical_material(spec.friction, spec.friction, spec.restitution)
        look = visuals.material(spec.color, spec.roughness, spec.metallic)
        size, center, turn = np.array(spec.size, float), np.zeros(3), sapien.Pose()
        half, labels = size / 2, []
        if spec.shape == "robotwin2":
            data, size, center = model_box(spec.model, spec.variant)
            turn, folder = sapien.Pose(q=Y_UP_TO_Z_UP), MODELS_DIR / spec.model
            builder.add_multiple_convex_collisions_from_file(str(folder / "collision" / f"base{spec.variant}.glb"),
                                                             scale=data["scale"], material=touch, decomposition="none")
            builder.add_visual_from_file(str(folder / "visual" / f"base{spec.variant}.glb"), scale=data["scale"])
        elif spec.shape == "mesh":
            builder.add_multiple_convex_collisions_from_file(f"{spec.model}/collision.glb", material=touch, decomposition="none")
            builder.add_visual_from_file(f"{spec.model}/visual.glb")
        elif spec.shape == "sphere":
            builder.add_sphere_collision(radius=half[0], material=touch)
            builder.add_sphere_visual(radius=half[0], material=look)
        elif spec.shape == "cylinder":
            upright = sapien.Pose(q=[0.7071068, 0, 0.7071068, 0])
            builder.add_cylinder_collision(upright, half[0], half[2], material=touch)
            builder.add_cylinder_visual(upright, half[0], half[2], material=look)
        elif spec.shape in ("box", "tray", "card"):
            builder.add_box_collision(half_size=half, material=touch)
            builder.add_box_visual(half_size=half, material=look)
        elif spec.shape == "stand":  # a top on a post and a foot
            for p, h in (([0, 0, half[2] - 0.015], [half[0], half[1], 0.015]), ([0, 0, -0.005], [0.03, 0.03, half[2] - 0.03]),
                         ([0, 0, -half[2] + 0.01], [half[0] * 0.75, half[1] * 0.75, 0.01])):
                builder.add_box_collision(sapien.Pose(p), h, material=touch)
                builder.add_box_visual(sapien.Pose(p), h, material=look)
        elif spec.shape == "cover":  # an upside-down box: hides a slot without touching what is under it
            wall = 0.003
            panels = [([0, 0, half[2] - wall], [half[0], half[1], wall])]
            panels += [([s * (half[0] - wall), 0, 0], [wall, half[1], half[2]]) for s in (-1, 1)]
            panels += [([0, s * (half[1] - wall), 0], [half[0], wall, half[2]]) for s in (-1, 1)]
            for p, h in panels:
                builder.add_box_collision(sapien.Pose(p), h, material=touch)
                builder.add_box_visual(sapien.Pose(p), h, material=look)
        elif spec.shape == "parts":
            center = np.array(spec.extra["center"], float)
            self._add_parts(builder, spec.extra["parts"], touch, spec)
        else:
            raise ValueError(f"unknown shape {spec.shape}")
        actor = builder.build(name=key)
        slots = {}
        if spec.shape == "tray":  # slots run from the robot's left to its right, letters upright from its side
            pitch = size[1] / len(spec.slots)
            face = sapien.Pose(q=[0.7071068, 0, 0, -0.7071068])
            for i, s in enumerate(spec.slots):
                slots[s] = np.array([0.0, size[1] / 2 - pitch * (i + 0.5)])
                m = visuals.label_material(s, (256, 256), color=(0.80, 0.80, 0.77), border=8)
                labels.append((visuals.plane_mesh(SLOT_SIZE / 2, SLOT_SIZE / 2, m), sapien.Pose([0, slots[s][1], half[2] + 0.0004]) * face))
        elif spec.shape == "card":  # printed on both faces
            m = visuals.label_material(spec.text, (640, 440), color=(0.95, 0.95, 0.92))
            for q, s in (([0.5, 0.5, -0.5, -0.5], -1), ([0.5, 0.5, 0.5, 0.5], 1)):
                labels.append((visuals.plane_mesh(half[1] * 0.97, half[2] * 0.97, m), sapien.Pose([s * (half[0] + 0.0004), 0, 0], q)))
        if labels:
            body = actor.find_component_by_type(sapien.render.RenderBodyComponent)
            actor.remove_component(body)  # shapes can only be attached before the body joins the scene
            new = sapien.render.RenderBodyComponent()
            for shape, local in [(sapien.render.RenderShapeBox(half, look), sapien.Pose()), *labels]:
                shape.local_pose = local
                new.attach(shape)
            actor.add_component(new)
        set_mass(actor, spec.mass)
        self._body(dict(actor=actor)).set_kinematic(fixed)
        for shape in self._body(dict(actor=actor)).get_collision_shapes():
            shape.set_patch_radius(0.008)      # a soft contact patch, so held objects resist twisting
            shape.set_min_patch_radius(0.004)
        item = dict(key=key, kind=spec.kind, id=spec.id, name=name, actor=actor, size=size, center=center, mesh_turn=turn,
                    slots=slots, mass=spec.mass, fixed=fixed, text=spec.text, model=spec.model, variant=spec.variant)
        if "opening" in spec.extra:
            item["opening"] = np.array([*spec.extra["opening"], size[2]])
        if "joint" in spec.extra:
            shell = self._scene.create_actor_builder()
            shell.set_physx_body_type("kinematic")
            self._add_parts(shell, spec.extra["shell"], touch, spec)
            whole, (mid, grip) = np.array(spec.extra["shell_size"], float), spec.extra["handle"]
            part = dict(id="", mesh_turn=sapien.Pose(), slots={}, mass=spec.mass, fixed=False, text="", of=item)
            item.update(joint=spec.extra["joint"], at=0.0, drive=None, anchor=sapien.Pose(),
                        shell=dict(part, key=f"{key}_shell", kind="surface", name=f"{name} shell", actor=shell.build(name=f"{key}_shell"), size=whole, center=np.array([0, 0, whole[2] / 2])),
                        handle=dict(part, key=key, kind="object", name=f"{name} handle", actor=actor, size=np.array(grip, float), center=np.array(mid, float)))
        self.items.append(item)
        return item

    @staticmethod
    def _add_parts(builder, parts, touch, spec):
        for p, size, color in parts:
            builder.add_box_collision(sapien.Pose(p), np.array(size) / 2, material=touch)
            builder.add_box_visual(sapien.Pose(p), np.array(size) / 2, material=visuals.material(color, spec.roughness, spec.metallic))

    # ---- reset and restore ----
    def reset(self, *, seed=None, options=None):
        """Rebuild the scene file's layout. seed varies positions by the scene's randomize ranges, seed None or 0 keeps
        them exact. options=dict(reset_info=...) rebuilds a recorded start instead."""
        self._reset_robot()
        self._hold_here()
        info = (options or {}).get("reset_info")
        self.reset_world(info) if info else self._build_scene(seed)
        self.goals = []
        self._scene.update_render()
        return self._get_obs(), self._get_reset_info()

    def _clear(self):
        for it in self.items:
            self._drop_actors(it)
        self.items, self._contacts_valid = [], False

    def reset_world(self, reset_info=None):
        self._clear()
        if reset_info is None:
            return
        for o in reset_info["items"]:
            spec = copy.deepcopy(catalog.get(o["id"]))
            spec.text = o.get("text", spec.text)
            item = self._build_item(spec, o["name"], o.get("fixed", False))
            if "joint" in item:
                self._anchor(item, sapien.Pose(o["anchor"][:3], o["anchor"][3:]))
            item["actor"].set_pose(sapien.Pose(o["pose"][:3], o["pose"][3:]))
            self._show_shell(item)
        for it in self.items:
            self._stop(it)

    def _build_scene(self, seed):
        rng, jitter = np.random.default_rng(seed or 0), self.scene_spec["randomize"]
        for _ in range(200):
            offsets = [rng.uniform(-1, 1, 3) if seed else np.zeros(3) for _ in self.scene_spec["objects"]]
            spots = [(o["x"] + d[0] * jitter["xy"], o["y"] + d[1] * jitter["xy"], o.get("yaw", 0) + d[2] * jitter["yaw"])
                     for o, d in zip(self.scene_spec["objects"], offsets)]
            for i, (o, d) in enumerate(zip(self.scene_spec["objects"], offsets)):
                if seed and "area" in o:  # [x from, x to, y from, y to]: anywhere in it, instead of near x, y
                    x0, x1, y0, y1 = o["area"]
                    spots[i] = (x0 + (x1 - x0) * (d[0] + 1) / 2, y0 + (y1 - y0) * (d[1] + 1) / 2, spots[i][2])
            self._clear()
            for o, (x, y, yaw) in zip(self.scene_spec["objects"], spots):
                self.add_object(o["id"], x, y, yaw, o.get("name"), o.get("text"), o.get("fixed", False), o.get("z"), o.get("at", 0.0))
            for o, it in zip(self.scene_spec["objects"], self.items):
                if "on" in o:  # stand it on (or in) another object
                    base = self.find(o["on"])
                    floor = self._box_frame(base).p[2] - base["size"][2] / 2 - self.table_top_z
                    top = floor + (base["size"][2] if base["kind"] != "container" else 0.02)
                    self._raise(it, top + 0.002)
            if not seed or not self._overlaps(jitter.get("gap", 0.005)):
                break
        else:
            raise RuntimeError("could not randomize this scene without objects overlapping. Lower randomize.xy")
        self.advance(SETTLE_S)
        for it, o in zip(self.items, self.scene_spec["objects"]):
            if o.get("hidden"):
                self.hide_object(it["name"])

    def _overlaps(self, gap=0.005):
        stacked = {o.get("name") or catalog.get(o["id"]).name for o in self.scene_spec["objects"] if "on" in o or o.get("hidden")}
        boxes = []
        for it in self.items:
            if it["name"] in stacked:
                continue
            for part in self.solids(it):
                f = self._box_frame(part)
                r = np.abs(f.to_transformation_matrix()[:2, :2]) @ (part["size"][:2] / 2)
                boxes.append((it, f.p[:2], r))
        return any(one is not two and (np.abs(p - q) < a + b + gap).all() for i, (one, p, a) in enumerate(boxes) for two, q, b in boxes[:i])

    def _get_reset_info(self):
        cameras = {c.name: dict(width=c.width, height=c.height, intrinsic=c.get_intrinsic_matrix()) for c in self.cameras}
        return dict(robot=self.lab_robot, scene=self.scene_spec, cameras=cameras, physics=self.physics.to_dict(),
                    items=[dict(id=it["id"], name=it["name"], text=it["text"], fixed=it["fixed"],
                                pose=np.concatenate([it["actor"].get_pose().p, it["actor"].get_pose().q]),
                                **(dict(anchor=np.concatenate([it["anchor"].p, it["anchor"].q])) if "joint" in it else {})) for it in self.items])

    def set_state(self, object_dict, sim_state, action_dict):
        """Put the robot and the objects already in the scene into a recorded state."""
        for it in self.items:
            pose = np.asarray(object_dict[it["key"]], float)
            it["actor"].set_pose(sapien.Pose(pose[:3], pose[3:]))
            self._show_shell(it)
            v = np.asarray(sim_state.get("object_velocity", {}).get(it["key"], np.zeros(6)), float)
            self._stop(it)
            self._set_velocity(it, v)
        self.robot.set_qpos(np.asarray(sim_state["robot_qpos"]))
        self.robot.robot.set_qvel(np.asarray(sim_state.get("robot_qvel", np.zeros(self.num_dofs))))
        cmd = {k: np.asarray(v, float).reshape(-1) for k, v in action_dict.items()}
        self.left_arm_joint_position_cmd = cmd["left_arm_joint_position_cmd"]
        self.right_arm_joint_position_cmd = cmd["right_arm_joint_position_cmd"]
        self.body_cmd = np.asarray(sim_state.get("body_cmd", self.body_cmd), float)
        grips = [float(cmd[f"{side}_arm_gripper_position_cmd"][0]) for side in ("left", "right")]
        self.left_arm_gripper_position_cmd, self.right_arm_gripper_position_cmd = self.last_gripper_cmd = grips
        self._sync_targets()
        for joint, target in zip(self.active_joints, self._target_qpos):
            joint.set_drive_target(target)
        self._drive_fingers(grips)
        self._contacts_valid = False
        self._scene.update_render()

    def get_sim_state(self):
        state = super().get_sim_state()
        if self.body is not None:
            state["body_cmd"] = self.body_cmd.copy()
        return state

    def restore(self, reset_info, object_dict, sim_state, action_dict):
        self.reset(options=dict(reset_info=reset_info))
        self.set_state(object_dict, sim_state, action_dict)
        return self._get_obs()

    def _grasp_quats(self, side, tilts=TILTS):
        if self.lab_robot in GALAXEA:
            return super()._grasp_quats(side, tilts)
        # the built robots' hand frames all have x along the fingers and y as the closing direction
        y = -1.0 if getattr(self.robot, f"{side}_ee_link").entity_pose.to_transformation_matrix()[1, 1] < 0 else 1.0
        quats = []
        for t in np.deg2rad(tilts):
            along, across = np.array([np.sin(t), 0, -np.cos(t)]), np.array([0, y, 0])
            quats.append(t3d.quaternions.mat2quat(np.stack([along, across, np.cross(along, across)], axis=1)))
        return quats

    # ---- goals ----
    def destination(self, goal, whole=False):
        """Where a goal's object should end up: frame of the surface or container, its size, and whether it is a container.
        whole: all of a drawer, not just the part that is open."""
        if goal.get("spot") is not None:  # a place on the table itself
            return dict(item=None, frame=sapien.Pose([*goal["spot"], self.table_top_z - 0.005]), size=np.array([SPOT_SIZE, SPOT_SIZE, 0.01]), open=False)
        dest = self.find(goal["dest"])
        frame, size = self._box_frame(dest), dest["size"]
        if "opening" in dest:
            size = dest["opening"]
        elif dest.get("joint", {}).get("kind") == "slide" and not whole:  # only what is out of the cabinet can be reached
            out = float(np.clip(self.joint_at(dest) - 0.002, 0.001, size[0]))
            frame, size = frame * sapien.Pose([(out - size[0]) / 2, 0, 0]), np.array([out, size[1], size[2]])
        if goal.get("slot"):
            x, y = dest["slots"][goal["slot"]]
            return dict(item=dest, frame=frame * sapien.Pose([x, y, 0]), size=np.array([SLOT_SIZE, SLOT_SIZE, size[2]]), open=False)
        return dict(item=dest, frame=frame, size=size, open=dest["kind"] == "container")

    def _held(self):
        held = set()
        for contact in self._scene.get_contacts() if self._contacts_valid else []:
            names = [body.entity.name for body in contact.bodies]
            if any("gripper" in n for n in names) and any(np.linalg.norm(p.impulse) > 1e-6 for p in contact.points):
                held.update(names)
        return held

    def pinched(self, side):
        """Whether both fingers of this hand touch the same object."""
        return bool(self._between(side))

    def held_by(self, side):
        """The item both fingers of this hand touch, or None. Something that can be held comes before the container the fingertips rest on."""
        both = self._between(side)
        return min((it for it in self.items if it["key"] in both), key=lambda it: it["kind"] != "object", default=None)

    def _between(self, side):
        touching = [set(), set()]
        for contact in self._scene.get_contacts() if self._contacts_valid else []:
            names = [b.entity.name for b in contact.bodies]
            for k in (0, 1):
                if (finger := f"{side}_gripper_finger_link{k + 1}") in names and any(np.linalg.norm(p.impulse) > 0 for p in contact.points):
                    touching[k].add(names[1 - names.index(finger)])
        return touching[0] & touching[1]

    def goal_met(self, goal, held=None):
        """in: the object's center is inside the container's walls and its lowest corner is below the rim.
        on: it rests on the slot or object with its center over it. Either way no gripper may touch it."""
        obj, d = self.find(goal["object"]), self.destination(goal, whole=True)
        if obj["key"] in (self._held() if held is None else held) or self.is_hidden(obj):
            return False
        tf = (d["frame"].inv() * self._box_frame(obj)).to_transformation_matrix()
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / 2 * obj["size"]
        p, lowest, half = tf[:3, 3], (corners @ tf[:3, :3].T + tf[:3, 3])[:, 2].min(), d["size"] / 2
        if d["item"] and "opening" in d["item"]:  # standing in the hole, not leaning on its rim
            return bool((np.abs(p[:2]) < half[:2]).all() and lowest < half[2] - 0.012 and tf[2, 2] > 0.97)
        if d["open"]:
            return bool((np.abs(p[:2]) < half[:2] - INSIDE_MARGIN).all() and lowest < half[2])
        return bool((np.abs(p[:2]) < half[:2]).all() and abs(lowest - half[2]) < 0.012)

    def _get_info(self):
        held = self._held() if self.goals else set()
        done = [self.goal_met(g, held) for g in self.goals]
        return dict(success=bool(done) and all(done), goals=done)

    @property
    def language_instruction(self):
        return getattr(self, "prompt", None) or self.scene_spec["instruction"]

    @language_instruction.setter
    def language_instruction(self, text):
        self.prompt = text

    # ---- pictures ----
    def camera(self, name):
        return {"scene": self.default_camera, **{c.name: c for c in self.cameras}}[name]

    def picture(self, name="scene"):
        camera = self.camera(name)
        camera.take_picture()
        return (camera.get_picture("Color")[..., :3] * 255).clip(0, 255).astype(np.uint8)

    def table_point(self, camera, u, v):
        """The table point (x, y) seen at image position (u, v), both 0 to 1. None if that pixel does not see the table plane."""
        cam = self.camera(camera)
        k, ext = cam.get_intrinsic_matrix(), cam.get_extrinsic_matrix()
        ray = ext[:3, :3].T @ np.linalg.inv(k) @ [u * cam.width, v * cam.height, 1]
        origin = -ext[:3, :3].T @ ext[:3, 3]
        s = (self.table_top_z - origin[2]) / ray[2] if abs(ray[2]) > 1e-9 else -1
        if s <= 0:
            return None
        x, y, _ = origin + s * ray
        cx, cy, _ = self.tabletop_center_in_world
        inside = abs(x - cx) < self.table_width / 2 and abs(y - cy) < self.table_length / 2
        return (float(x), float(y)) if inside else None
