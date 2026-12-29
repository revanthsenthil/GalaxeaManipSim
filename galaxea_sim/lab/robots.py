"""The robots the lab knows. r1lite and r1pro are Kalie's. The others are built by robot_build.py from their makers' files.

All of them take the same action: left arm joints, left gripper, right arm joints, right gripper. A single arm is the right
arm and its left arm is empty. Robots with a moving body (wheels, lift, legs) also accept the body joints at the end."""
import json
from dataclasses import dataclass, field

import numpy as np
import sapien

from galaxea_sim import ASSETS_DIR
from galaxea_sim.robots.bimanual import BimanualRobot
from galaxea_sim.utils.sapien_utils import get_link_by_name

SIDES = ("left", "right")


@dataclass
class RobotSpec:
    name: str
    label: str
    kind: str                        # single arm, two arms, wheeled humanoid, legged humanoid
    embodiment: str                  # the name G0.5 knows it by
    home: dict = field(default_factory=dict)         # side -> arm joints. Taken from the average pose in G0.5's data
    table: tuple = (0.5, 0.75)       # table center x, height
    body: dict = field(default_factory=dict)         # home body pose, see Body
    head: tuple = ()                 # mount link (None: the room), eye, look at (world, at the home pose), vertical field of view in deg
    wrist: tuple = (-0.075, 0.075)   # wrist camera: along the fingers and above them, from the hand frame, m
    wrist_fov: float = 62            # vertical, deg
    open_start: bool = False         # start with open grippers, as in most of G0.5's data for the robot
    policy_sign: dict = field(default_factory=dict)  # side -> per joint sign between this model and G0.5's data
    obstacle_x: tuple = (0.25, 0.85)  # the part of the table the planner must avoid, from the robot outwards
    view: tuple = ((0.95, -0.95, 0.62), (-0.22, 0.03, 0.10), 42)  # room camera: eye and look-at from the table center, field of view

    @property
    def body_fields(self):
        return Body.FIELDS.get(self.name, ()) + (("x",) if self.name == "tienkung" else ())

    @property
    def sides(self):
        return tuple(s for s in SIDES if s in self.home) or SIDES


def _mirror(q, signs):
    return [a * b for a, b in zip(q, signs)]


ROOM = ((1.45, -1.75, 0.75), (-0.38, 0.05, 0.02), 40)  # further back, to see a whole robot
_YAM = [0.0, 0.02, 0.05, -0.10, 0.0, 0.0]
_UR = [-1.17, -1.76, -1.66, -1.70, -1.00, -0.43]
_GALBOT = [1.53, -1.31, -0.54, -1.98, 0.05, 0.15, -0.06]
_AGIBOT = [-1.35, 0.76, 0.61, -0.99, 1.02, 1.30, -0.18]
_TIENKUNG = [-0.63, 0.40, -0.50, -1.07, 0.30, -0.26, -0.17]
SPECS = {s.name: s for s in (
    RobotSpec("r1lite", "Galaxea R1 Lite", "wheeled humanoid", "galaxea_r1lite"),
    RobotSpec("r1pro", "Galaxea R1 Pro", "wheeled humanoid", "galaxea_r1pro"),
    RobotSpec("franka", "Franka FR3 + Robotiq 2F-85", "single arm", "Droid_Franka",
              home=dict(right=[0.0, 0.0, 0.0, -2.20, 0.0, 2.25, 0.0]), head=(None, (0.10, 0.62, 1.32), (0.50, 0.0, 0.80), 50)),
    RobotSpec("widowx", "WidowX 250S", "single arm", "Bridge", home=dict(right=[0.0, -0.75, 0.75, 0.0, 1.25, 0.0]),
              head=(None, (0.12, -0.40, 1.28), (0.50, 0.0, 0.78), 50), wrist=(-0.06, 0.065), obstacle_x=(0.36, 0.85), open_start=True),
    RobotSpec("yam", "I2RT YAM pair", "two arms", "bimanual_yam",
              # start folded, cameras as in the pictures of allenai's YAM recordings (30 Hz), which G0.5 most likely learned from
              home=dict(left=_YAM, right=_YAM), head=(None, (0.46, 0.0, 1.48), (0.48, 0.0, 0.75), 54), wrist=(0.0, 0.07), wrist_fov=58, open_start=True),
    RobotSpec("yam_real", "I2RT YAM pair, as in our lab", "two arms", "bimanual_yam",
              home=dict(left=_YAM, right=_YAM), head=(None, (0.46, 0.0, 1.48), (0.48, 0.0, 0.75), 54), wrist=(0.0, 0.07), wrist_fov=58, open_start=True),
    RobotSpec("ur5", "UR5e pair + Robotiq 2F-85", "two arms", "robomindv2_UR5",
              home=dict(left=_UR, right=[1.17, -np.pi + 1.76, 1.66, -np.pi + 1.70, 1.00, 0.43]),
              head=(None, (-0.02, 0.0, 1.50), (0.50, 0.0, 0.76), 60), view=ROOM, open_start=True),
    RobotSpec("galbot", "Galbot G1", "wheeled humanoid", "robocoin_galbot_g1", home=dict(left=_GALBOT, right=_mirror(_GALBOT, [-1] * 7)),
              body=dict(x=-0.12, height=1.05), head=("head_link2", (0.17, 0, 0.13), (0.50, 0.0, 0.76), 60), view=ROOM),
    RobotSpec("agibot", "AgiBot G1", "wheeled humanoid", "robocoin_agibot_g1", home=dict(left=_AGIBOT, right=_mirror(_AGIBOT, [-1] * 7)),
              body=dict(x=-0.16, height=0.35, lean=0.3), head=("head_link2", None, (0.50, 0.0, 0.76), 60), view=ROOM, open_start=True),
    RobotSpec("tienkung", "TienKung 2.0 Pro", "legged humanoid", "robomindv2_Tienkung_gripper",
              home=dict(left=_TIENKUNG, right=_mirror(_TIENKUNG, [1, -1, -1, 1, -1, 1, -1])), table=(0.5, 0.80),
              policy_sign=dict(right=[-1, 1, 1, -1, 1, -1, 1]), body=dict(x=-0.05, height=0.95, lean=0.35), head=("camera_head_link", None, (0.50, 0.0, 0.81), 60), view=ROOM, open_start=True),
)}


# ---- moving bodies ----
def _two_link(target, v1, v2, bend):
    """Rotations (about +y) of two planar links v1 then v2, given as (x, z), that end at target. bend: which way the middle goes."""
    l1, l2, d = np.linalg.norm(v1), np.linalg.norm(v2), np.linalg.norm(target)
    if not abs(l1 - l2) < d < l1 + l2:
        raise ValueError("out of reach for the legs")
    heading = lambda v: np.arctan2(v[0], v[1])  # noqa: E731  # angle from +z towards +x: what a turn about +y adds to
    a = np.arccos((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d))
    h1 = heading(target) + bend * a
    rest = np.asarray(target) - l1 * np.array([np.sin(h1), np.cos(h1)])
    wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi  # noqa: E731
    return wrap(h1 - heading(v1)), wrap(heading(rest) - heading(v2))


class Body:
    """Turns a body pose into joint positions: x, y (m) and yaw (rad) of the base, height (m) and lean (rad, forward) of the
    trunk, waist (rad, to the left). Each robot uses the ones it has."""
    FIELDS = dict(galbot=("x", "y", "yaw", "height", "lean", "waist"), agibot=("x", "y", "yaw", "height", "lean"),
                  tienkung=("height", "lean", "waist"))
    RANGES = dict(galbot=dict(height=(0.55, 1.05), lean=(-0.1, 0.6), waist=(-1.5, 1.5)), agibot=dict(height=(0.0, 0.54), lean=(0.0, 1.2)),
                  tienkung=dict(height=(0.62, 0.985), lean=(-0.1, 0.8), waist=(-2.0, 2.0)))

    def __init__(self, robot, home):
        self.robot, self.home = robot, dict(x=0.0, y=0.0, yaw=0.0, height=0.0, lean=0.0, waist=0.0) | home
        self.fields = self.FIELDS[robot]

    def joints(self, **pose):
        """{joint name: position} for this pose. What is not given stays at its home value."""
        if unknown := set(pose) - set(self.fields):
            raise ValueError(f"{self.robot} cannot move its {', '.join(sorted(unknown))}. It has {', '.join(self.fields)}")
        p = self.home | pose
        for k, (lo, hi) in self.RANGES[self.robot].items():
            p[k] = float(np.clip(p[k], lo, hi))
        base = dict(torso_base_x=p["x"], torso_base_y=p["y"], torso_base_yaw=p["yaw"])
        if self.robot == "agibot":
            return dict(base, torso_lift=p["height"], torso_pitch=p["lean"])
        if self.robot == "galbot":  # ankle, knee and hip joints fold like a Z, the trunk stays over the same spot
            up = np.array([np.sin(p["lean"]), np.cos(p["lean"])]) * 0.224
            a1, a2 = _two_link(np.array([0.107, p["height"]]) - [0.134, 0.132] - up, (-0.417, 0.170), (0.390, -0.001), -1)
            return dict(base, torso_leg1=a1, torso_leg2=a1 - a2, torso_leg3=p["lean"] - a2, torso_leg4=p["waist"], torso_leg5=0.0)
        # tienkung: feet flat on the floor at x, the pelvis above and a little behind them when it leans
        dx, drop = -0.25 * np.sin(p["lean"]) , p["height"] - 0.055
        c, s = np.cos(p["lean"]), np.sin(p["lean"])
        hip = np.array([-0.132 * s, -0.132 * c])  # from the pelvis
        a1, a2 = _two_link(np.array([-dx, -drop]) - hip, (0.0, -0.40), (0.0, -0.40), -1)
        legs = dict(hip_pitch=a1 - p["lean"], knee_pitch=a2 - a1, ankle_pitch=-a2)
        return dict(torso_pelvis_x=p["x"] + dx, torso_pelvis_z=p["height"], torso_pelvis_pitch=p["lean"], torso_waist=p["waist"],
                    **{f"torso_{side}_{j}": v for side in SIDES for j, v in legs.items()})


# ---- simulation ----
def look_at(eye, target, up=(0, 0, 1)):
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    left = np.cross(up, f)
    left /= np.linalg.norm(left)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = np.stack([f, left, np.cross(f, left)], 1), eye
    return sapien.Pose(m)


class LabRobot(BimanualRobot):
    """A robot from robot_build.py. Subclassed per robot by robot_class()."""
    spec: RobotSpec = None

    def __init__(self, scene, init_qpos=None):
        self.sides = self.spec.sides
        folder = ASSETS_DIR / self.name
        if not (folder / "robot.urdf").exists():
            raise FileNotFoundError(f"the {self.spec.label} is not built yet. Run: python -m galaxea_sim.lab robots --build {self.spec.name}")
        self.grippers = json.loads((folder / "gripper.json").read_text())
        self.max_open = {s: g["max_open"] for s, g in self.grippers.items()}
        self.body = Body(self.spec.name, self.spec.body) if self.spec.body else None
        ee = {s: f"{s}_gripper_link" if s in self.sides else "world" for s in SIDES}
        super().__init__(
            scene, urdf_path=f"{self.name}/robot.urdf", robot_origin_xyz=[0, 0, 0], robot_origin_quat=[1, 0, 0, 0], joint_stiffness=1e5,
            joint_damping=4e3, init_qpos=init_qpos, touch_link_names=[f"{s}_gripper_finger_link{k}" for s in self.sides for k in (1, 2)],
            left_arm_joint_key="left_arm_joint", right_arm_joint_key="right_arm_joint", torso_joint_key="torso_",
            left_gripper_joint_key="left_gripper_finger_joint", right_gripper_joint_key="right_gripper_finger_joint",
            left_ee_link_name=ee["left"], right_ee_link_name=ee["right"], left_control_frame_name="world", right_control_frame_name="world")

    def home_qpos(self, names):
        at = {f"{s}_arm_joint{i}": q for s in self.sides for i, q in enumerate(self.spec.home[s], 1)}
        if self.spec.open_start:
            for g in self.grippers.values():
                at.update({f["joint"]: g["max_open"] * sign for f, sign in zip(g["fingers"], self.gripper_finger_sign)})
        if self.body:
            at.update(self.body.joints())
        return [float(at.get(n, 0.0)) for n in names]

    def _load_robot(self):
        given, self.init_qpos = self.init_qpos, None
        super()._load_robot()
        self.init_qpos = list(given) if given is not None else self.home_qpos(self.active_joint_names)
        self.robot.set_qpos(self.init_qpos)
        self.left_init_ee_pose, self.right_init_ee_pose = self.left_ee_link.get_entity_pose(), self.right_ee_link.get_entity_pose()
        self._mount_cameras()

    @property
    def link_side(self):
        """Link name -> 1 for the left arm's links, 2 for the right arm's."""
        out = {}
        for bit, side in ((1, "left"), (2, "right")):
            for link in self.links:  # parents come first
                joint = link.joint.name if link.joint else ""
                if joint == f"{side}_arm_joint1" or (link.parent and out.get(link.parent.name) == bit):
                    out[link.name] = bit
        return out

    def _mount_cameras(self):
        mount, eye, target, fov = self.spec.head
        self._cameras = [self._camera("head", mount, eye, target, 1280, 720, fov)]
        for side in self.sides:
            hand = get_link_by_name(self.links, f"{side}_gripper_link").entity_pose
            back, above = self.spec.wrist
            flip = 1.0 if hand.to_transformation_matrix()[2, 2] > 0 else -1.0  # the hand frame's z may point down: stay on top
            local = look_at(np.array([back, 0, above * flip]), [0.075, 0, 0], up=(0, 0, flip))
            self._cameras.append(self._camera(f"{side}_hand", f"{side}_gripper_link", None, None, 640, 360, self.spec.wrist_fov, local))

    def _camera(self, name, mount, eye, target, w, h, fov, local=None):
        camera = sapien.render.RenderCameraComponent(w, h)
        camera.set_fovy(np.deg2rad(fov), True)
        camera.near, camera.far, camera.name = 0.01, 100.0, name
        if mount is None:
            entity = sapien.Entity()
            entity.name = name
            entity.add_component(camera)
            entity.set_pose(look_at(np.array(eye), target))
            self._scene.add_entity(entity)
            return camera
        link = get_link_by_name(self.links, mount)
        if local is None:
            at = link.entity_pose
            local = at.inv() * look_at(at.p + (eye or (0.10, 0, 0.05)), target)
        link.entity.add_component(camera)
        camera.local_pose = local
        return camera

    @property
    def cameras(self):
        return self._cameras


def robot_class(spec):
    if not (ASSETS_DIR / "lab_robots" / spec.name / "gripper.json").exists():
        raise FileNotFoundError(f"the {spec.label} is not built on this computer yet. Run: python -m galaxea_sim.lab robots --build {spec.name}")
    return type(f"Lab_{spec.name}", (LabRobot,), dict(name=f"lab_robots/{spec.name}", spec=spec))
