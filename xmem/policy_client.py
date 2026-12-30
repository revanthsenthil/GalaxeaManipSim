"""Drive a GalaxeaManipSim env with a running GalaxeaVLA G0.5 policy server (msgpack over WebSocket).

The server serves one action per call from a cached chunk and asks for a new observation (camera images and joint
state) when the chunk runs out. Parts of the robot that G0.5 leaves out of an action keep their last command.
"""
import functools

import msgpack
import numpy as np
from PIL import Image
from transforms3d import quaternions
from websockets.sync.client import connect

GRIPPER_OPEN_M = 0.05  # sim finger joint travel (G0.5 uses 0 closed .. 100 open)
PARTS = ("left_arm", "left_gripper", "right_arm", "right_gripper")
# How each kind of robot is described to G0.5: image name -> camera (None: a black image), parts, value of an open gripper,
# images the real camera takes upside down, width images are shrunk to, and the most a joint may be told to move in one step (what the real DROID controller allows).
R1 = dict(images=dict(head_rgb="head", left_wrist_rgb="left_hand", right_wrist_rgb="right_hand"), sides=("left", "right"), open=100.0)
# per_step: actions G0.5 plans per control step (YAM pairs were recorded at 30 Hz, the simulator is controlled at 15 Hz)
# squeeze: in the YAM data the gripper's command is its measured opening, so holding something is commanded with hardly any
# force. While both fingers touch an object and G0.5 does not ask to open (by 2 mm), close by this much more, m per finger.
PAIR = dict(R1, open=1.0, frequency=30, per_step=2, squeeze=0.008)
# closed, open: gripper values in G0.5's data for the robot (closed is 0 where not given)
LAYOUTS = dict(bimanual_yam=PAIR, robomindv2_Tienkung_gripper=PAIR, robocoin_galbot_g1=dict(PAIR, closed=0.105, open=0.921),
               robocoin_agibot_g1=dict(PAIR, closed=0.184, open=1.0),
               agibot_beta_agibot_gripper=dict(PAIR, closed=35.0, open=123.0),  # the same robot in AgiBot World, gripper in its own units
               # a Robotiq reports 0 open to 255 closed, 230 with nothing between the fingers. Plans move twice as far per action
               robomindv2_UR5=dict(PAIR, closed=230 / 255, open=5 / 255, frequency=15, per_step=1),
               # Bridge: G0.5 is given and plans the hand's pose, 5 a second, so each plan is held for 3 control steps
               Bridge=dict(images=dict(image="head", dummy_wrist_left=None, dummy_wrist_right=None), sides=("right",), open=1.0, frequency=5,
                           hold=3, squeeze=0.008, hand_pose=True),
               Droid_Franka=dict(images=dict(exterior_image="head", wrist_image="right_hand", dummy_wrist_right=None),
                                 sides=("right",), open=1.0, upside_down=("wrist_image",), width=320, max_step=0.2, frequency=15))


# ---- msgpack + numpy wire format (same as GalaxeaVLA src/g05/utils/websocket/msgpack.py) ----
def _pack(obj):
    if isinstance(obj, np.ndarray):
        return {"__ndarray__": True, "data": obj.tobytes(), "dtype": obj.dtype.str, "shape": obj.shape}
    if isinstance(obj, np.generic):
        return {"__npgeneric__": True, "data": obj.item(), "dtype": obj.dtype.str}
    return obj


def _unpack(obj):
    obj = {(k.decode() if isinstance(k, bytes) else k): v for k, v in obj.items()}
    if "__ndarray__" in obj:
        return np.ndarray(buffer=obj["data"], dtype=np.dtype(obj["dtype"]), shape=tuple(obj["shape"]))
    if "__npgeneric__" in obj:
        return np.dtype(obj["dtype"]).type(obj["data"])
    return obj


packb = functools.partial(msgpack.packb, default=_pack)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack)


def rgb(camera):
    camera.take_picture()
    return (camera.get_picture("Color")[..., :3] * 255).clip(0, 255).astype(np.uint8)


class HandPose:
    """The WidowX's hand pose the way the Bridge data gives it: the point between the fingertips from the robot's base, with a hand
    that points straight down as zero rotation. x, y, z, then the rotation as a quaternion x, y, z, w."""
    TIP = 0.065  # m from the simulator's hand frame to that point, along the fingers
    DOWN = np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]])

    def __init__(self, env):
        robot = env.robot.articulation
        self.model, self.links = robot.create_pinocchio_model(), [link.name for link in robot.get_links()]
        self.base, self.hand = self.links.index("base_link"), self.links.index("right_gripper_link")
        self.arm, self.limits = np.asarray(env.right_arm_joint_indices), robot.get_qlimits()

    def _hand(self, qpos):
        self.model.compute_forward_kinematics(qpos)
        base, hand = (self.model.get_link_pose(i).to_transformation_matrix() for i in (self.base, self.hand))
        pose = np.linalg.inv(base) @ hand
        return pose[:3, 3] + self.TIP * pose[:3, 0], pose[:3, :3]

    def read(self, qpos):
        point, turn = self._hand(qpos)
        w, x, y, z = quaternions.mat2quat(turn @ self.DOWN.T)
        return np.float32([*point, x, y, z, w])

    def joints(self, qpos, pose):
        """Arm joints that bring the hand to this pose, or as near as they get, starting from qpos."""
        qpos, turn = np.array(qpos, float), quaternions.quat2mat([pose[6], *pose[3:6]]) @ self.DOWN
        for _ in range(20):
            point, now = self._hand(qpos)
            axis, angle = quaternions.quat2axangle(quaternions.mat2quat(now.T @ turn))
            angle = (angle + np.pi) % (2 * np.pi) - np.pi
            error = np.concatenate([now.T @ (pose[:3] - point), axis * angle])
            if np.linalg.norm(error[:3]) < 5e-4 and abs(angle) < 2e-3:
                break
            j = self.model.compute_single_link_local_jacobian(qpos, self.hand)[:, self.arm]
            j[:3] -= np.cross([self.TIP, 0, 0], j[3:].T).T  # at the fingertips, not the hand frame
            step = j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), error)
            qpos[self.arm] = np.clip(qpos[self.arm] + np.clip(step, -0.2, 0.2), *self.limits[self.arm].T)
        return qpos[self.arm]


class G05Policy:
    def __init__(self, server, embodiment):
        self.server, self.embodiment = server, embodiment
        self.ws, self.need_obs, self.command = None, True, None
        self.layout = LAYOUTS.get(embodiment, R1)

    def reset(self, env):
        """Start a new episode on the server. The robot's current pose and gripper commands are the hold command."""
        if self.ws is None:
            self.ws = connect(self.server, max_size=None, open_timeout=10)
            unpackb(self.ws.recv())  # server hello: {"action_steps": N}
        self.ws.send(packb({"__reset__": True}))
        unpackb(self.ws.recv())
        self.need_obs, self.held = True, 0
        self.hand = HandPose(env) if self.layout.get("hand_pose") else None
        qpos = env.robot.get_qpos()
        self.command = dict(left_arm=qpos[env.left_arm_joint_indices], left_gripper=np.array([env.last_gripper_cmd[0]]),
                            right_arm=qpos[env.right_arm_joint_indices], right_gripper=np.array([env.last_gripper_cmd[1]]))

    def observation(self, env, prompt):
        qpos, layout = env.robot.get_qpos(), self.layout
        closed = layout.get("closed", 0.0)
        cameras = dict(zip(("head", "left_hand", "right_hand"), env.cameras)) if len(env.cameras) == 3 else {c.name: c for c in env.cameras}
        images, state = {}, {}
        for name, camera in layout["images"].items():
            image = np.zeros((224, 224, 3), np.uint8) if camera is None else rgb(cameras[camera])
            if camera and "width" in layout:
                image = np.asarray(Image.fromarray(image).resize((layout["width"], round(layout["width"] * image.shape[0] / image.shape[1])), Image.BILINEAR))
            if name in layout.get("upside_down", ()):
                image = image[::-1, ::-1]
            images[name] = np.ascontiguousarray(image.transpose(2, 0, 1))
        for side in layout["sides"]:
            if self.layout.get("hand_pose"):
                state[f"{side}_ee_pose"] = HandPose(env).read(qpos)
            else:
                state[f"{side}_arm"] = (qpos[getattr(env, f"{side}_arm_joint_indices")] * self.sign(env, side)).astype(np.float32)
            finger = qpos[getattr(env, f"{side}_gripper_joint_indices")[0]]
            state[f"{side}_gripper"] = np.float32([closed + finger / self.opening(env, side) * (layout["open"] - closed)])
        obs = dict(images=images, state=state, task=prompt, embodiment_type=self.embodiment)
        return dict(obs, frequency=layout["frequency"]) if "frequency" in layout else obs

    @staticmethod
    def sign(env, side):
        """Per joint, -1 where this robot's model turns the other way than in G0.5's data."""
        return np.array(getattr(getattr(env, "spec", None), "policy_sign", {}).get(side, 1.0))

    @staticmethod
    def opening(env, side):
        """How far one finger opens, m."""
        return getattr(env, "max_open", (GRIPPER_OPEN_M,) * 2)[side == "right"]

    def act(self, env, prompt):
        """One control step. Returns (env action, observation sent to G0.5 or None, G0.5's raw action dict)."""
        obs, resp = None, dict(action={})
        self.held = self.held % self.layout.get("hold", 1) + 1
        for _ in range(self.layout.get("per_step", 1) if self.held == 1 else 0):
            new = self.observation(env, prompt) if self.need_obs else None
            obs = new or obs
            self.ws.send(packb(new or {}))
            resp = unpackb(self.ws.recv())
            if "error" in resp:
                raise RuntimeError(resp["error"].get("message", resp["error"]))
            self.need_obs = resp.get("need_obs", True)
            self._follow(env, resp["action"])
        return np.concatenate([self.command[p] for p in PARTS]), obs, resp["action"]

    def _follow(self, env, action):
        """Take over the parts G0.5 commands. A part it leaves out keeps its last command."""
        for side in self.layout["sides"]:
            arm, grip = f"{side}_arm", f"{side}_gripper"
            if arm in action:
                goal = np.asarray(action[arm], dtype=np.float64).reshape(-1) * self.sign(env, side)
                if "max_step" in self.layout:
                    now = env.robot.get_qpos()[getattr(env, f"{side}_arm_joint_indices")]
                    goal = now + (goal - now) * min(1.0, self.layout["max_step"] / max(np.abs(goal - now).max(), 1e-9))
                self.command[arm] = goal
            if f"{side}_ee_pose" in action:
                now = env.robot.get_qpos()
                now[getattr(env, f"{side}_arm_joint_indices")] = self.command[arm]
                self.command[arm] = self.hand.joints(now, np.asarray(action[f"{side}_ee_pose"], float).reshape(-1))
            if grip in action:
                g = float(np.asarray(action[grip]).reshape(-1)[0])
                closed = self.layout.get("closed", 0.0)
                goal = np.clip((g - closed) / (self.layout["open"] - closed), 0.0, 1.0) * self.opening(env, side)
                if "squeeze" in self.layout:
                    now = env.robot.get_qpos()[getattr(env, f"{side}_gripper_joint_indices")[0]]
                    if goal < now + 0.002 and env.pinched(side):
                        goal = max(min(goal, now) - self.layout["squeeze"], 0.0)
                self.command[grip] = np.array([goal])
