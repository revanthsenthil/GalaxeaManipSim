"""Load recorded demos, old and new, and play them back.

Formats: lab episodes (rollouts), kitting demos and failed attempts (collect_kitting.py), the November block-stacking demos
(~/rll/r1lite-sim collect_aligned.py), and upstream collect_demos.py block stacking.

exact playback puts every recorded state back, so it shows what happened. physics playback sends the recorded commands
through the current physics from the same start, so it shows whether the demo still works.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .catalog import slug

SIDES = ("left", "right")
LEGACY_BLOCKS = dict(block1=("red_cube", "red cube"), block2=("green_cube", "green cube"))


@dataclass
class Demo:
    path: Path
    robot: str
    kind: str                       # lab, kitting or blocks
    instruction: str
    reset_info: dict                # what LabEnv.reset needs
    objects: dict                   # key -> (T, 7) poses
    qpos: np.ndarray
    commands: dict                  # upper_body_action_dict arrays
    actions: np.ndarray             # commands to apply, in order
    first: int                      # actions[k] leads to state first + k
    prompts: list = field(default_factory=list)
    success: object = None
    qvel: object = None
    velocities: dict = field(default_factory=dict)
    init_qpos: object = None
    body_cmd: object = None         # robots with a moving body

    def __len__(self):
        return len(self.qpos)

    def state(self, t):
        sim = dict(robot_qpos=self.qpos[t], object_velocity={k: v[t] for k, v in self.velocities.items()})
        if self.qvel is not None:
            sim["robot_qvel"] = self.qvel[t]
        if self.body_cmd is not None:
            sim["body_cmd"] = self.body_cmd[t]
        return {k: v[t] for k, v in self.objects.items()}, sim, {k: v[t] for k, v in self.commands.items()}


def _read(group):
    return {k: _read(v) if isinstance(v, h5py.Group) else v[()] for k, v in group.items()}


def _meta_for(path):
    """The meta_info.json entry of a demo that keeps its layout there."""
    for folder in (path.parent, path.parent.parent):
        meta = folder / "meta_info.json"
        if meta.exists():
            entries = json.loads(meta.read_text())
            named = [m for m in entries if m.get("file") == path.name]
            if named:
                return named[0]
            index = path.stem.split("_")[-1]
            if index.isdigit() and int(index) < len(entries):
                return entries[int(index)]
    raise ValueError(f"{path.name}: no meta_info.json entry, so its starting layout is unknown")


def load_demo(path):
    path = Path(path).expanduser().resolve()
    with h5py.File(path, "r") as f:
        attrs = {k: v for k, v in f.attrs.items()}
        if not {"object_dict", "upper_body_action_dict", "upper_body_observations"} <= set(f):
            raise ValueError(f"{path.name} is not a simulator demo (it has {', '.join(f)})")
        objects, commands = _read(f["object_dict"]), _read(f["upper_body_action_dict"])
        observed = {k: v[()] for k, v in f["upper_body_observations"].items() if not k.startswith(("rgb", "depth"))}
        lower, sim = _read(f["lower_body_observations"]), _read(f["sim_state"]) if "sim_state" in f else {}
        prompts = [p.decode() if isinstance(p, bytes) else str(p) for p in f["language_instruction"][()]]
        stored_actions = f["action"][()] if "action" in f else None
    commands = {k: v for k, v in commands.items() if k.endswith("position_cmd")}
    actions = np.concatenate([commands[f"{s}_arm_{part}_position_cmd"] for s in SIDES for part in ("joint", "gripper")], 1)
    common = dict(path=path, commands=commands, prompts=prompts, qvel=sim.get("robot_qvel"), body_cmd=sim.get("body_cmd"), velocities=sim.get("object_velocity", {}))
    if attrs.get("format") == "xmem-lab-1":
        info, meta = json.loads(attrs["reset_info_json"]), json.loads(attrs["meta_json"])
        if "body_cmd" in sim:
            actions = np.concatenate([actions, sim["body_cmd"]], 1)
        return Demo(robot=meta["robot"], kind="lab", instruction=meta["instruction"], reset_info=info, objects=objects,
                    qpos=sim["robot_qpos"], actions=actions[1:], first=1, success=meta["result"]["success"], **common)
    arm_dof = observed["left_arm_joint_position"].shape[1]
    robot = "r1lite" if arm_dof == 6 else "r1pro"
    if sim:  # kitting: every row is the state after its command
        info = _meta_for(path)
        items = info["reset_info"]["items"]
        keys, count = [], 0
        for it in items:
            keys.append("container" if it["kind"] == "container" else f"object_{count}")
            count += it["kind"] != "container"
        new = [dict(id=slug(it["name"]), name=it["name"], pose=it["pose"]) for it in items]
        rename = {old: slug(it["name"]) for old, it in zip(keys, new)}
        common["velocities"] = {rename[k]: v for k, v in common["velocities"].items()}
        failed = path.parent.name == "failed"
        return Demo(robot=robot, kind="kitting", instruction=prompts[0], reset_info=dict(items=new),
                    objects={rename[k]: v for k, v in objects.items()}, qpos=sim["robot_qpos"],
                    actions=actions[1:] if failed else actions, first=1 if failed else 0,
                    success=info.get("success", False), init_qpos=info.get("init_qpos"), **common)
    if set(objects) != set(LEGACY_BLOCKS):
        raise ValueError(f"{path.name}: only block-stacking demos are supported in this older format (it has {', '.join(objects)})")
    aligned = "alignment" in attrs  # rows hold the state before their command. Upstream's rows hold the state after it
    start = json.loads(attrs["reset_info_json"]) if "reset_info_json" in attrs else _meta_for(path)["reset_info"]
    info = dict(items=[dict(id=i, name=n, pose=start[f"{b}_pose"]) for b, (i, n) in LEGACY_BLOCKS.items()])
    qpos = _legacy_qpos(robot, observed, lower["torso_joint_position"])
    return Demo(robot=robot, kind="blocks", instruction="stack the green cube on the red cube", reset_info=info,
                objects={slug(n): objects[b] for b, (_, n) in LEGACY_BLOCKS.items()}, qpos=qpos,
                actions=stored_actions if stored_actions is not None else actions, first=1 if aligned else 0,
                success=bool(attrs.get("replay_success", True)), init_qpos=[*qpos[0]], **common)


def _legacy_qpos(robot, observed, torso):
    """Joint vector in the simulator's order (torso, then arms and fingers interleaved left/right)."""
    sign = [1, -1] if robot == "r1lite" else [1, 1]
    arms = np.stack([observed["left_arm_joint_position"], observed["right_arm_joint_position"]], 2).reshape(len(torso), -1)
    grips = [observed[f"{s}_arm_gripper_position"] * g for s in SIDES for g in sign]
    return np.concatenate([torso, arms, *grips], 1)


def find_demos(folders):
    """Demo files under these folders, newest first."""
    found = {p.resolve() for f in map(Path, folders) for p in (f.expanduser().rglob("*.h5") if f.expanduser().exists() else ())
             if "g05_inputs" not in p.parts}
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def start(env, demo):
    """Put env at the demo's first state."""
    if env.lab_robot != demo.robot:
        raise ValueError(f"this demo is for the {demo.robot}, and the scene has the {env.lab_robot}")
    if demo.init_qpos is not None:
        env.robot.init_qpos = [float(q) for q in demo.init_qpos]
    env.reset(options=dict(reset_info=demo.reset_info))
    env.set_state(*demo.state(0))
    env.language_instruction = demo.instruction


def play(env, demo, mode="exact"):
    """Yields (t, max object distance from the recording in m) after moving env to each recorded step."""
    start(env, demo)
    yield 0, 0.0
    if mode == "exact":
        for t in range(1, len(demo)):
            env.set_state(*demo.state(t))
            yield t, 0.0
        return
    if mode != "physics":
        raise ValueError("mode must be exact or physics")
    if demo.first == 0:  # row 0 is already the result of action 0: begin from the layout itself
        env.reset(options=dict(reset_info=demo.reset_info))
    for k, action in enumerate(demo.actions):
        env.step(action)
        t = min(demo.first + k, len(demo) - 1)
        now = {it["key"]: it["actor"].get_pose().p for it in env.items}
        yield t, max(float(np.linalg.norm(now[key] - poses[t][:3])) for key, poses in demo.objects.items())


def compare_physics(env, demo):
    """Re-run a demo's commands in the current physics. An object agrees if it ends within 3 cm of where it was recorded."""
    worst = 0.0
    for _, worst_now in play(env, demo, "physics"):
        worst = max(worst, worst_now)
    env.advance(0.5)
    end = {it["name"]: round(float(np.linalg.norm(it["actor"].get_pose().p - demo.objects[it["key"]][-1][:3])), 4) for it in env.items}
    return dict(demo=str(demo.path), recorded_success=demo.success, same_outcome=all(v < 0.03 for v in end.values()),
                final_error_m=end, largest_error_m=round(worst, 4))


# ---- video ----
def composite(env, caption="", width=1280, detail=True):
    """One frame: the room view, with the head and wrist cameras down the right side."""
    main = Image.fromarray(env.picture("scene")).resize((width * 3 // 4 // 2 * 2, width * 27 // 64 // 2 * 2), Image.LANCZOS)
    side = width - main.width
    bar = 40
    canvas = Image.new("RGB", (width, main.height + bar), (18, 19, 21))
    canvas.paste(main, (0, bar))
    draw, font = ImageDraw.Draw(canvas), ImageFont.load_default(size=19)
    h = main.height // 3
    labels = dict(head="head" if len(env.arm_sides) == 2 else "room", left_hand="left wrist", right_hand="right wrist" if len(env.arm_sides) == 2 else "wrist")
    for i, (name, label) in enumerate((c.name, labels.get(c.name, c.name)) for c in env.cameras) if detail else ():
        im = Image.fromarray(env.picture(name))
        im.thumbnail((side - 6, h - 6), Image.LANCZOS)
        spot = (main.width + 6, bar + i * h + (h - im.height) // 2)
        canvas.paste(im, spot)
        draw.text((spot[0] + 6, spot[1] + 4), label, font=ImageFont.load_default(size=13), fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    draw.text((12, bar / 2), caption, font=font, fill=(238, 238, 235), anchor="lm")
    return np.asarray(canvas)


def render_video(env, demo, out, mode="exact", every=1, note=""):
    """Render a demo to an mp4. Returns the path."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(out, fps=15 / every, codec="libx264", pixelformat="yuv420p", macro_block_size=2, ffmpeg_params=["-crf", "18", "-threads", "2"]) as video:
        for t, error in play(env, demo, mode):
            if t % every == 0:
                drift = f"   {error * 100:.1f} cm from recording" if mode == "physics" else ""
                prompt = demo.prompts[min(t, len(demo.prompts) - 1)] or demo.instruction
                video.append_data(composite(env, f"{t / 15:5.1f} s   {prompt}{drift}   {note}"))
    return out
