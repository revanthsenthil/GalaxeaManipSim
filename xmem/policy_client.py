"""Drive a GalaxeaManipSim env with a running GalaxeaVLA G0.5 policy server (msgpack over WebSocket).

The server serves one action per call from a cached chunk and asks for a new observation (camera images and joint
state) when the chunk runs out. Parts of the robot that G0.5 leaves out of an action keep their last command.
"""
import functools

import msgpack
import numpy as np
from PIL import Image
from websockets.sync.client import connect

GRIPPER_OPEN_M = 0.05  # sim finger joint travel (G0.5 uses 0 closed .. 100 open)
PARTS = ("left_arm", "left_gripper", "right_arm", "right_gripper")
# How each kind of robot is described to G0.5: image name -> camera (None: a black image), parts, value of an open gripper,
# images the real camera takes upside down, width images are shrunk to, and the most a joint may be told to move in one step (what the real DROID controller allows).
R1 = dict(images=dict(head_rgb="head", left_wrist_rgb="left_hand", right_wrist_rgb="right_hand"), sides=("left", "right"), open=100.0)
# per_step: actions G0.5 plans per control step (YAM pairs were recorded at 30 Hz, the simulator is controlled at 15 Hz)
# squeeze: in the YAM data the gripper's command is its measured opening, so holding something is commanded with hardly any
# force. While both fingers touch an object and G0.5 does not ask to open (by 2 mm), close by this much more, m per finger.
LAYOUTS = dict(bimanual_yam=dict(R1, open=1.0, frequency=30, per_step=2, squeeze=0.008),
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
        self.need_obs = True
        qpos = env.robot.get_qpos()
        self.command = dict(left_arm=qpos[env.left_arm_joint_indices], left_gripper=np.array([env.last_gripper_cmd[0]]),
                            right_arm=qpos[env.right_arm_joint_indices], right_gripper=np.array([env.last_gripper_cmd[1]]))

    def observation(self, env, prompt):
        qpos, layout = env.robot.get_qpos(), self.layout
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
            state[f"{side}_arm"] = qpos[getattr(env, f"{side}_arm_joint_indices")].astype(np.float32)
            finger = qpos[getattr(env, f"{side}_gripper_joint_indices")[0]]
            state[f"{side}_gripper"] = np.float32([finger / self.opening(env, side) * layout["open"]])
        obs = dict(images=images, state=state, task=prompt, embodiment_type=self.embodiment)
        return dict(obs, frequency=layout["frequency"]) if "frequency" in layout else obs

    @staticmethod
    def opening(env, side):
        """How far one finger opens, m."""
        return getattr(env, "max_open", (GRIPPER_OPEN_M,) * 2)[side == "right"]

    def act(self, env, prompt):
        """One control step. Returns (env action, observation sent to G0.5 or None, G0.5's raw action dict)."""
        obs = None
        for _ in range(self.layout.get("per_step", 1)):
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
                goal = np.asarray(action[arm], dtype=np.float64).reshape(-1)
                if "max_step" in self.layout:
                    now = env.robot.get_qpos()[getattr(env, f"{side}_arm_joint_indices")]
                    goal = now + (goal - now) * min(1.0, self.layout["max_step"] / max(np.abs(goal - now).max(), 1e-9))
                self.command[arm] = goal
            if grip in action:
                g = float(np.asarray(action[grip]).reshape(-1)[0])
                goal = np.clip(g / self.layout["open"], 0.0, 1.0) * self.opening(env, side)
                if "squeeze" in self.layout:
                    now = env.robot.get_qpos()[getattr(env, f"{side}_gripper_joint_indices")[0]]
                    if goal < now + 0.002 and env.pinched(side):
                        goal = max(min(goal, now) - self.layout["squeeze"], 0.0)
                self.command[grip] = np.array([goal])
