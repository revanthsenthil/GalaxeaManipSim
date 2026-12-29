"""Builds the lab's extra robots from their makers' own model files into one common layout.

    python -m galaxea_sim.lab robots --build

Every robot comes out as assets/lab_robots/<name>/robot.urdf plus gripper.json, with the same names:
    left_arm_joint1..n, right_arm_joint1..n     the arms (a single arm is the right arm, as in G0.5's data)
    torso_*                                     base, legs, waist and head
    <side>_gripper_finger_joint1, 2             what closes the gripper, and <side>_linkage_* the bars that follow it
    <side>_gripper_link                         the hand frame: x along the fingers, y the closing direction, 3.7 cm
                                                behind the middle of the finger pads (where Kalie's planner expects it)
    <side>_gripper_finger_link1, 2              the finger pads
"""
import json
import os
import subprocess
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import trimesh

from galaxea_sim import ASSETS_DIR

from .robot_tree import Tree, frame, pose, read_mjcf, read_urdf, turn, usd_meshes

SOURCES = Path(os.environ.get("ROBOT_MODELS", Path.home() / "rll/robot-models-src"))
OUT = ASSETS_DIR / "lab_robots"
PAD = 0.037  # scripted_kitting.PAD
# folder: (repository, commit, parts needed, license)
REPOS = dict(
    menagerie=("google-deepmind/mujoco_menagerie", "0b8773a", ["/franka_fr3/", "/robotiq_2f85/", "/trossen_wx250s/", "/i2rt_yam/", "/universal_robots_ur5e/"], "Apache-2.0, BSD-2/3, MIT"),
    galbot=("GalaxyGeneralRobotics/galbot_one_golf_description", "b27007d", ["/*"], "Apache-2.0"),
    tienkung=("Open-X-Humanoid/TienKung_URDF", "6ce4972", ["/README.md", "/tiangong2pro_urdf/"], "see repository"),
    genie_sim=("AgibotTech/genie_sim", "ae14ebb", ["/source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg/G1_omnipicker/"], "MPL-2.0"))
AGIBOT_USD = "https://huggingface.co/datasets/agibot-world/GenieSimAssets/resolve/main/robot/G1_omnipicker/configuration/G1_omnipicker_base.usd"  # CC BY-NC-SA 4.0
WHITE, DARK, ALU = ((0.80, 0.81, 0.82, 1), 0.35, 0.0), ((0.055, 0.058, 0.065, 1), 0.45, 0.0), ((0.62, 0.63, 0.65, 1), 0.35, 0.8)


def fetch():
    SOURCES.mkdir(parents=True, exist_ok=True)
    for name, (repo, commit, parts, _) in REPOS.items():
        folder = SOURCES / name
        if folder.exists():
            continue
        git = lambda *a: subprocess.run(["git", "-C", str(folder), *a], check=True)  # noqa: E731
        subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", f"https://github.com/{repo}.git", str(folder)], check=True)
        git("sparse-checkout", "set", "--no-cone", *parts)
        git("checkout", "-q", commit)
    usd = SOURCES / "agibot_g1" / "G1_omnipicker_base.usd"
    if not usd.exists():
        usd.parent.mkdir(exist_ok=True)
        subprocess.run(["curl", "-sfL", "-o", str(usd), AGIBOT_USD], check=True)


# ---- grippers ----
def finish_gripper(tree, side, base, fingers, approach, closing, tip_back=0.012, pad_len=0.024):
    """Rebuild a gripper as two fingers that slide, which is how the grip force can be controlled cleanly.

    fingers: two (finger link, [{joint: position}, ...]) with the maker's joint positions from closed to open. Along these a
    finger may only shift, not turn. The first one is on the side `closing` points to. approach, closing: directions in the
    base link. Bars of the original linkage stay as moving parts without contact: they follow the finger through a table.
    Returns {fingers: [...], max_open} for the simulator, openings in m from the middle to one pad."""
    a, c = np.asarray(approach, float), np.asarray(closing, float)
    w, signs = np.cross(a, c), (1, -1)
    paths = []
    for name, samples in fingers:
        at = []
        for q in samples:
            fk = tree.fk(q)
            at.append(np.linalg.inv(fk[base]) @ fk[name])
        worst = max(np.linalg.norm(m[:3, :3] - at[0][:3, :3]) for m in at)
        if worst > 0.02:
            raise ValueError(f"{name} turns by {worst:.3f} rad while it opens")
        paths.append(at)
    solid = []
    for name, _ in fingers:
        fk, own = tree.fk(), [name]
        for l in tree.values():
            if l.parent in own:
                own.append(l.name)
        rel = {n: np.linalg.inv(fk[name]) @ fk[n] for n in own}
        solid.append(dict(
            links=own, mass=max(sum(tree[n].mass for n in own), 0.02),
            visuals=[(m.copy().apply_transform(rel[n]), *look) for n in own for m, *look in tree[n].visuals],
            collisions=[m.copy().apply_transform(rel[n]) for n in own for m in tree[n].collisions]))
    points = lambda k, m: np.concatenate([v.vertices for v in solid[k]["collisions"]]) @ m[:3, :3].T + m[:3, 3]  # noqa: E731
    n = len(paths[0]) // 4
    tip = np.mean([(points(k, paths[k][n]) @ a).max() for k in (0, 1)])
    middle_w = np.mean([(p @ w)[(p @ a) > tip - 0.03].mean() for k in (0, 1) for p in [points(k, paths[k][n])]])

    def face(k, m):  # the surface facing the other finger, over the pad's length
        p = points(k, m)
        zone = p[((p @ a) > (p @ a).max() - tip_back - pad_len / 2) & (np.abs(p @ w - middle_w) < 0.012)]
        return (zone @ c * signs[k]).min()
    faces = [np.array([face(k, m) for m in paths[k]]) for k in (0, 1)]
    middle_c = (faces[0][0] - faces[1][0]) / 2
    spec, tips = [], []
    for k, (s, (name, samples)) in enumerate(zip(signs, fingers)):
        opening = faces[k] - s * middle_c
        along = np.array([m[:3, 3] @ a for m in paths[k]])
        order = np.argsort(opening)
        table = lambda v: np.round(np.asarray(v)[order], 6).tolist()  # noqa: E731
        zero = int(order[0])
        side_w = np.array([p @ w for p in points(k, paths[k][n]) if p @ a > tip - tip_back - pad_len / 2])
        width = float(np.clip(np.ptp(side_w), 0.012, 0.026))
        # the pad's frame when the finger is shut: x along the fingers, y the closing direction
        pad = frame(a * (tip - tip_back + along[zero] - along[n]) + c * middle_c + w * middle_w, a, c)
        shut = paths[k][zero].copy()
        shut[:3, 3] -= c * s * opening[zero]
        into = np.linalg.inv(pad) @ shut
        follow = {}
        for l in list(tree.values()):  # the bars
            if l.joint in samples[0] and l.name not in solid[k]["links"]:
                q0 = samples[zero][l.joint]
                l.origin, old = l.origin @ l.motion(q0), l.joint
                l.joint, l.limits, l.effort, l.velocity = f"{side}_linkage_{k + 1}{len(follow) + 1}", (-3.2, 3.2), 50.0, 20.0
                l.collisions, l.mass, l.inertia = [], 0.02, np.eye(3) * 2e-5
                follow[l.joint] = table([q[old] - q0 for q in samples])
        tree.drop(name)
        parent, at = base, pad
        if np.ptp(along) > 2e-4:  # the pad also moves along the hand while it swings open
            slide = tree.add(f"{side}_gripper_slide{k + 1}", base, pad, joint=f"{side}_linkage_{k + 1}0", kind="prismatic", axis=(1, 0, 0),
                             limits=(-0.2, 0.2), effort=500.0, mass=0.03, inertia=np.eye(3) * 2e-5)
            follow[slide.joint] = table(along - along[zero])
            parent, at = slide.name, np.eye(4)
        tree.add(f"{side}_gripper_finger_link{k + 1}", parent, at, joint=f"{side}_gripper_finger_joint{k + 1}", kind="prismatic",
                 axis=(0, s, 0), limits=(-0.002, float(opening.max()) + 0.002), effort=200.0, mass=solid[k]["mass"], inertia=np.eye(3) * 5e-5,
                 visuals=[(m.apply_transform(into), *look) for m, *look in solid[k]["visuals"]],
                 collisions=[m.apply_transform(into) for m in solid[k]["collisions"]]
                 + [trimesh.creation.box([pad_len, 0.004, width], pose([0, s * 0.0015, 0]))])  # flat rubber, 0.5 mm proud
        spec.append(dict(joint=f"{side}_gripper_finger_joint{k + 1}", opening=table(np.maximum(opening, 0)), follow=follow))
        tips.append(opening.max())
    tree.add(f"{side}_gripper_link", base, frame(a * (tip - tip_back - PAD) + c * middle_c + w * middle_w, a, c))
    print(f"  {side} gripper opens to {2e3 * min(tips):.1f} mm, fingertips {tip:.3f} m from the hand's base")
    return dict(max_open=round(float(min(tips)), 5), fingers=spec)


def geared(ranges, n=25):
    """Joint positions that all move together from closed to open. ranges: {joint: (closed, open)}."""
    return [{j: lo + (hi - lo) * t for j, (lo, hi) in ranges.items()} for t in np.linspace(0, 1, n)]


def robotiq():
    """2F-85. Its fingers stay parallel: the inner bar carries the finger, the outer knuckle only follows."""
    g = read_mjcf(SOURCES / "menagerie/robotiq_2f85/2f85.xml")
    g.freeze({f"{side}_coupler_joint": 0.0 for side in ("left", "right")})
    g["base"].collisions = [trimesh.creation.cylinder(0.042, 0.08, transform=pose([0, 0, 0.035]))]
    g["base_mount"].collisions = []
    return g.rename(lambda n: f"gripper_{n}")


def add_robotiq(tree, side, parent, at):
    tree.attach(robotiq().rename(lambda n: f"{side}_{n}", lambda n: f"{side}_{n}"), parent, at)
    base, fk = f"{side}_gripper_base", tree.fk()
    fingers = [(f"{side}_gripper_{f}_follower", geared({f"{side}_{f}_spring_link_joint": (0.8, 0.0), f"{side}_{f}_follower_joint": (-0.8, 0.0),
                                                        f"{side}_{f}_driver_joint": (0.8, 0.0)})) for f in ("right", "left")]
    right, left = (np.linalg.inv(fk[base]) @ fk[f"{side}_gripper_{f}_spring_link"] for f in ("right", "left"))
    closing = (right[:3, 3] - left[:3, 3]) * [1, 1, 0]
    return finish_gripper(tree, side, base, fingers, (0, 0, 1), closing / np.linalg.norm(closing))


def arm_names(tree, joints, side, effort=None):
    for i, name in enumerate(joints, 1):
        l = tree.joint(name)
        l.joint = f"{side}_arm_joint{i}"
        if effort:
            l.effort = effort[i - 1]
    return tree


def world(children):
    """children: (tree, pose of its root in the world, prefix or "")."""
    t = Tree()
    t.add("world", None)
    for tree, at, prefix in children:
        t.attach(tree.rename(lambda n: f"{prefix}{n}") if prefix else tree, "world", at)
    return t


def add_stand(tree, x, y, top, size=(0.10, 0.10), style=DARK):
    """A post from the floor to an arm's foot."""
    name = f"stand_{len([n for n in tree if n.startswith('stand')])}"
    h = top - 0.02
    parts = [trimesh.creation.box([2 * size[0], 2 * size[1], 0.02], pose([0, 0, h + 0.01])),
             trimesh.creation.box([0.14, 0.14, h], pose([0, 0, h / 2])),
             trimesh.creation.box([0.42, 0.42, 0.03], pose([0, 0, 0.015]))]
    link = tree.add(name, "world", pose([x, y, 0]))
    link.visuals = [(m, *style) for m in parts]
    return tree


def on_wheels(tree, root):
    """Put a planar base between the world and the robot's root: forward, sideways and turning."""
    t = Tree()
    t.add("world", None)
    t.add("base_slide_x", "world", joint="torso_base_x", kind="prismatic", axis=(1, 0, 0), limits=(-3, 3), effort=1e4, mass=1.0, inertia=np.eye(3) * 0.1)
    t.add("base_slide_y", "base_slide_x", joint="torso_base_y", kind="prismatic", axis=(0, 1, 0), limits=(-3, 3), effort=1e4, mass=1.0, inertia=np.eye(3) * 0.1)
    t.add("base_turn", "base_slide_y", joint="torso_base_yaw", kind="revolute", axis=(0, 0, 1), limits=(-3.2, 3.2), effort=1e4, mass=1.0, inertia=np.eye(3) * 0.1)
    return t.attach(tree, "base_turn")


# ---- robots ----
def franka():
    t = read_mjcf(SOURCES / "menagerie/franka_fr3/fr3.xml")
    arm_names(t, [f"fr3_joint{i}" for i in range(1, 8)], "right", [87, 87, 87, 87, 12, 12, 12])
    # turned as in DROID: it closes sideways when joint 7 is 0
    spec = add_robotiq(t, "right", "fr3_link7", pose([0, 0, 0.107]) @ turn((0, 0, 1), -np.pi / 2))
    t = add_stand(world([(t, pose([0, 0, 0.75]), "")]), 0, 0, 0.75)
    return t, dict(right=spec)


def widowx():
    t = read_mjcf(SOURCES / "menagerie/trossen_wx250s/wx250s.xml")
    t.paint(lambda n, c: DARK)
    arm_names(t, ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"], "right", [20, 25, 18, 5, 5, 3])
    for f in ("left", "right"):
        t[f"{f}_finger_link"].visuals = [(m, *DARK) for m, *_ in t[f"{f}_finger_link"].visuals]
    t = t.rename(lambda n: "right_gripper_" + n if "finger" in n else n)
    # past the maker's 15 mm lower limit, so that the bare fingers can shut
    spec = finish_gripper(t, "right", "gripper_link", [("right_gripper_left_finger_link", geared(dict(left_finger=(0.0096, 0.037)))),
                                                       ("right_gripper_right_finger_link", geared(dict(right_finger=(-0.0096, -0.037))))],
                          (1, 0, 0), (0, 1, 0))
    return world([(t, pose([0.20, 0, 0.75]), "")]), dict(right=spec)


def yam(right_y=-0.30, stroke=0.0375, long_fingers=False):
    arms, specs = [], {}
    for side, y in (("left", 0.30), ("right", right_y)):
        t = read_mjcf(SOURCES / "menagerie/i2rt_yam/yam.xml")
        arm_names(t, [f"joint{i}" for i in range(1, 7)], side, [28, 28, 28, 10, 10, 10])
        for f in ("left", "right"):  # each finger is three bodies welded together
            finger = t[f"link_{f}_finger"]
            for part in (f"{f[0]}f_rot", f"{f[0]}f_down"):
                at = np.linalg.inv(t.fk()[f"link_{f}_finger"]) @ t.fk()[part]
                finger.collisions += [m.copy().apply_transform(at) for m in t[part].collisions]
            t.drop(f"{f[0]}f_rot")
        t = t.rename(lambda n: f"{side}_gripper_{n}" if "finger" in n else f"{side}_{n}", lambda n: n if n.startswith(side) and "arm" in n else f"{side}_{n}")
        fk = t.fk()
        inv = np.linalg.inv(fk[f"{side}_link_6"])
        f1, f2 = (inv @ fk[f"{side}_gripper_link_{f}_finger"] for f in ("left", "right"))
        slide = f1[:3, :3] @ np.array(t.joint(f"{side}_left_finger").axis)
        specs[side] = finish_gripper(t, side, f"{side}_link_6", [
            (f"{side}_gripper_link_left_finger", geared({f"{side}_left_finger": (0.0, stroke)})),
            (f"{side}_gripper_link_right_finger", geared({f"{side}_right_finger": (0.0, -stroke)}))], (0, 0, 1), slide)
        if long_fingers:
            black = ((0.012, 0.012, 0.013, 1.0), *DARK[1:]) if len(DARK) > 1 else ((0.012, 0.012, 0.013, 1.0),)
            for l in t.values():
                l.visuals = [(m, *black) for m, *_ in l.visuals]
            for k, s in ((1, 1), (2, -1)):  # printed fingers that carry on past the maker's pads and sit 3.5 cm above them
                finger, tip = t[f"{side}_gripper_finger_link{k}"], 0.070 - PAD  # tips 7 cm ahead of the hand frame
                plate = trimesh.creation.box([tip + 0.02, 0.005, 0.026], pose([(tip - 0.02) / 2, s * 0.0025, 0.034]))
                rib = trimesh.creation.box([tip + 0.01, 0.010, 0.006], pose([(tip - 0.03) / 2, s * 0.009, 0.034]))
                foot = trimesh.creation.box([0.022, 0.012, 0.045], pose([-0.012, s * 0.008, 0.022]))
                finger.visuals += [(m, *black) for m in (plate, rib, foot)]
                finger.collisions += [plate.copy()]
        arms.append((t, pose([0.10, y, 0.75]), ""))
    t = world(arms)
    return add_stand(add_stand(t, 0.08, 0.30, 0.75, (0.08, 0.08)), 0.08, right_y, 0.75, (0.08, 0.08)), specs


def yam_real():
    """The YAM pair in our lab, as its December recordings show it: long printed fingers, black arms, further apart. The finger
    shape and the distance between the arms are read from the pictures, not measured. See xmem/REAL2SIM.md."""
    return yam(right_y=-0.43, stroke=0.048, long_fingers=True)


def ur5(top=1.52, half=0.30):
    """Hung upside down from a beam like a pair of shoulders. The dataset does not say how its arms are mounted. This mount is
    the one that makes its average joint angles reach forward with the grippers down."""
    arms, specs = [], {}
    for side, y in (("left", half), ("right", -half)):
        t = read_mjcf(SOURCES / "menagerie/universal_robots_ur5e/ur5e.xml")
        arm_names(t, ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
                  side, [150, 150, 150, 28, 28, 28])
        s = 1 if side == "left" else -1  # the real joints turn 720 deg. Keep each arm on one side of its folds, as in the data
        for i, (lo, hi) in enumerate(((-3.0, 0.8), (-3.1, -0.2), (-2.8, -0.2), (-3.4, 0.4), (-3.0, 0.1), (-3.1, 3.1)), 1):
            if i in (2, 4):  # mirrored about -90 deg
                lo, hi = (lo, hi) if s > 0 else (-np.pi - hi, -np.pi - lo)
            t.joint(f"{side}_arm_joint{i}").limits = tuple(sorted((lo, hi) if i in (2, 4) else (s * lo, s * hi)))
        t = t.rename(lambda n: f"{side}_{n}")
        specs[side] = add_robotiq(t, side, f"{side}_wrist_3_link", pose([0, 0.1, 0]) @ turn((1, 0, 0), -np.pi / 2))
        # upside down, then turned so that the average pose reaches forward
        arms.append((t, pose([0.0, y, top]) @ turn((0, 0, 1), -np.pi / 2) @ turn((1, 0, 0), np.pi), ""))
    t = world(arms)
    frame_ = t.add("gantry", "world")
    frame_.visuals = [(m, *DARK) for m in (
        trimesh.creation.box([0.12, 2 * half + 0.34, 0.08], pose([0, 0, top + 0.04])),
        trimesh.creation.box([0.42, 0.12, 0.08], pose([-0.21, 0, top + 0.04])),
        trimesh.creation.box([0.12, 0.12, top + 0.08], pose([-0.40, 0, (top + 0.08) / 2])),
        trimesh.creation.box([0.55, 0.75, 0.03], pose([-0.35, 0, 0.015])))]
    return t, specs


def galbot():
    t = read_urdf(SOURCES / "galbot/urdf/galbot_one_golf_fixed_base.urdf")
    mimics = t.mimics
    t.freeze({"head_joint1": 0.0, "head_joint2": 0.35})
    for i in range(1, 6):
        t.joint(f"leg_joint{i}").joint = f"torso_leg{i}"
    specs = {}
    for side in ("left", "right"):
        arm = [f"{side}_arm_joint{i}" for i in range(1, 8)]
        arm_names(t, arm, side)
        main = f"{side}_gripper_joint"
        base = f"{side}_gripper_base_link"
        k = lambda f, j: mimics[f"{side}_gripper_{f}_{j}_joint"][1]  # noqa: E731
        fingers = [(f"{side}_gripper_{f}_finger_link", geared({
            f"{side}_gripper_{f}_inner_knuckle_joint": (0.0, 1.70 * k(f, "inner_knuckle")), f"{side}_gripper_{f}_finger_joint": (0.0, 1.70 * k(f, "finger")),
            (main if f == "r" else f"{side}_gripper_l_knuckle_joint"): (0.0, 1.70 * (1 if f == "r" else k("l", "knuckle")))})[::-1]) for f in "rl"]
        fk = t.fk({**fingers[0][1][12], **fingers[1][1][12]})
        inv = np.linalg.inv(fk[base])
        r, l = (inv @ fk[f[0]] for f in fingers)
        tcp = (inv @ fk[f"{side}_gripper_tcp_link"])[:3, 3]
        approach = np.round(tcp / np.linalg.norm(tcp))
        closing = r[:3, 3] - l[:3, 3]
        closing -= (closing @ approach) * approach
        specs[side] = finish_gripper(t, side, base, fingers, approach, closing / np.linalg.norm(closing))
    return on_wheels(t, "base_link"), specs


def omnipicker_path(t, s, part, d, inv, fk, reach=1.25, n=25):
    """Joint positions of one omnipicker finger from shut to open. The maker's file leaves the loop open: the second bar's
    far end is pinned to the finger 10.3 mm inside the finger's own hinge (read off the meshes). A spring keeps the
    finger's angle, so it is taken as constant."""
    g = 30 if s == "l" else 70
    names = {i: f"idx{g + d + {1: 1, 2: 9, 3: 2, 4: 3}[i]}_gripper_{s}_{part}_joint{i}" for i in (1, 2, 3, 4)}
    hinge = {i: (inv @ fk[f"gripper_{s}_{part}_link{i}"])[:3, 3] for i in (1, 2, 3, 4)}
    out = np.sign(hinge[4][1])
    axis = {i: (inv @ fk[f"gripper_{s}_{part}_link{i}"])[:3, :3] @ t[f"gripper_{s}_{part}_link{i}"].axis for i in (1, 2, 3, 4)}
    a, b, c, p = (hinge[i][1:] for i in (1, 2, 3, 4))
    pin = p - [out * 0.0103, 0]
    ang = lambda v: np.arctan2(v[1], v[0])  # noqa: E731
    l1, l3, path, last = np.linalg.norm(c - a), np.linalg.norm(p - c), [], c
    for turn_ in np.linspace(0, reach, n):
        ca, sa = np.cos(-out * turn_), np.sin(-out * turn_)
        p2 = b + np.array([[ca, -sa], [sa, ca]]) @ (pin - b) + [out * 0.0103, 0]
        v, dist = p2 - a, np.linalg.norm(p2 - a)
        x = (l1 ** 2 - l3 ** 2 + dist ** 2) / (2 * dist)
        if l1 ** 2 < x ** 2:
            break
        foot, up = a + v / dist * x, np.sqrt(l1 ** 2 - x ** 2) * np.array([-v[1], v[0]]) / dist
        last = min((foot + up, foot - up), key=lambda q: np.linalg.norm(q - last))
        t1, t3 = ang(last - a) - ang(c - a), ang(p2 - last) - ang(p - c)
        wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi  # noqa: E731
        sx = {i: np.sign(axis[i][0]) for i in axis}  # hinges run along +-x of the hand
        path.append({names[1]: sx[1] * wrap(t1), names[2]: sx[2] * -out * turn_, names[3]: sx[3] * wrap(t3 - t1), names[4]: sx[4] * wrap(-t3)})
    return path


def agibot():
    meshes = usd_meshes(SOURCES / "agibot_g1/G1_omnipicker_base.usd")
    folder = SOURCES / "genie_sim/source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg/G1_omnipicker"
    t = read_urdf(folder / "G1_omnipicker.urdf", load=lambda name: [])
    for name, parts in meshes.items():
        if name in t:
            t[name].visuals = [(m, c or (0.8, 0.8, 0.8, 1), 0.4, 0.0) for m, c in parts]
            t[name].collisions = [m for m, _ in parts] if "link4" in name else [trimesh.util.concatenate([m for m, _ in parts])]
    t["base_link"].collisions = []  # its hull would swallow the arms
    t.freeze({"idx11_head_joint1": 0.0, "idx12_head_joint2": 0.35})
    t.joint("idx01_body_joint1").joint, t.joint("idx02_body_joint2").joint = "torso_lift", "torso_pitch"
    specs = {}
    for side, s, n, g in (("left", "l", 2, 30), ("right", "r", 6, 70)):
        arm_names(t, [f"idx{n}{i}_arm_{s}_joint{i}" for i in range(1, 8)], side)
        base = f"gripper_{s}_base_link"
        fk = t.fk()
        inv = np.linalg.inv(fk[base])
        fingers = [(f"gripper_{s}_{part}_link4", omnipicker_path(t, s, part, d, inv, fk)) for part, d in (("inner", 0), ("outer", 10))]
        p1, p2 = ((inv @ fk[f[0]])[:3, 3] for f in fingers)
        approach = np.round((p1 + p2) / np.linalg.norm(p1 + p2))
        closing = (p1 - p2) - ((p1 - p2) @ approach) * approach
        specs[side] = finish_gripper(t, side, base, fingers, approach, closing / np.linalg.norm(closing))
    return on_wheels(t, "base_link"), specs


def tienkung():
    folder = SOURCES / "tienkung/tiangong2pro_urdf"
    t = read_urdf(folder / "urdf/tiangong2.0_pro_urdf.urdf", mesh_dir=folder / "meshes")
    dark = ("shoulder_roll", "elbow_pitch", "hip_roll", "hip_pitch", "ankle", "camera", "wrist", "head_yaw", "head_pitch", "tcp", "imu")
    t.paint(lambda n, c: DARK if any(d in n for d in dark) else WHITE)
    t.freeze({"head_yaw_joint": 0.0, "head_roll_joint": 0.0, "head_pitch_joint": 0.40})
    specs = {}
    for side, s in (("left", "l"), ("right", "r")):
        arm_names(t, [f"{j}_{s}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_yaw", "wrist_pitch", "wrist_roll")], side)
        for j in ("hip_roll", "hip_pitch", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll"):
            t.joint(f"{j}_{s}_joint").joint = f"torso_{side}_{j}"
        # the maker's model ends at the wrist. The dataset's gripper is not published, so a Robotiq stands in
        at = t[f"{side}_tcp_link"].origin @ turn((1, 0, 0), np.pi) @ turn((0, 0, 1), np.pi / 2)  # the hand hangs along -z
        wrist = f"wrist_roll_{s}_link"
        at = at @ pose([0, 0, -0.045])  # closer than the palm of the hand it replaces, on a short adapter
        t[wrist].visuals.append((trimesh.creation.cylinder(0.030, 0.045, sections=40, transform=at @ pose([0, 0, -0.0215])), *DARK))
        t.drop(f"{side}_tcp_link")
        specs[side] = add_robotiq(t, side, wrist, at)
    t.joint("body_yaw_joint").joint = "torso_waist"
    out = Tree()
    out.add("world", None)
    out.add("pelvis_slide_x", "world", joint="torso_pelvis_x", kind="prismatic", axis=(1, 0, 0), limits=(-1, 1), effort=1e4, mass=1.0, inertia=np.eye(3) * 0.1)
    out.add("pelvis_slide_z", "pelvis_slide_x", joint="torso_pelvis_z", kind="prismatic", axis=(0, 0, 1), limits=(0, 1.5), effort=1e4, mass=1.0, inertia=np.eye(3) * 0.1)
    out.add("pelvis_lean", "pelvis_slide_z", joint="torso_pelvis_pitch", kind="revolute", axis=(0, 1, 0), limits=(-1, 1.5), effort=1e4, mass=1.0, inertia=np.eye(3) * 0.1)
    return out.attach(t, "pelvis_lean"), specs


BUILDERS = dict(franka=franka, widowx=widowx, yam=yam, yam_real=yam_real, ur5=ur5, galbot=galbot, agibot=agibot, tienkung=tienkung)


def build(name):
    print(name)
    tree, grippers = BUILDERS[name]()
    folder = OUT / name
    path = tree.write(folder, name)
    (folder / "gripper.json").write_text(json.dumps(grippers, indent=1))
    write_srdf(path, tree)
    return path


def write_srdf(urdf, tree):
    """The pairs of links the planner need not check: those mplib finds always or never touching, and overlapping covers."""
    from mplib.urdf_utils import generate_srdf
    path = urdf.with_name("robot_mplib.srdf")
    path.unlink(missing_ok=True)
    generate_srdf(urdf, num_samples=4000)
    doc = ElementTree.parse(path)
    root, solid = doc.getroot(), [l.name for l in tree.values() if l.collisions]
    def chain(n):
        out = []
        while n:
            out.append(n)
            n = tree[n].parent
        return out
    side = lambda n: next((s for m in chain(n) for s in ("left", "right") if tree[m].joint == f"{s}_arm_joint1"), None)  # noqa: E731
    outer = {m for m in solid for n in chain(m) if tree[n].joint and tree[n].joint.endswith(("arm_joint5", "arm_joint6"))}
    trunk = {m for n in tree if tree[n].joint in ("left_arm_joint1", "right_arm_joint1") for m in chain(tree[n].parent)}
    for e in root.findall("disable_collisions"):  # 4000 random poses are too few to call an arm and another part "never" touching
        a, b = e.get("link1"), e.get("link2")
        if e.get("reason") == "Never" and a in tree and b in tree and side(a) != side(b) and (side(a) and side(b) or ({a, b} & outer and {a, b} & trunk)):
            root.remove(e)
    known = {frozenset((e.get("link1"), e.get("link2"))) for e in root.findall("disable_collisions")}

    for i, a in enumerate(solid):
        for b in solid[:i]:
            ca, cb = chain(a), chain(b)
            common = next(n for n in ca if n in cb)
            moving = [n for n in ca[:ca.index(common)] + cb[:cb.index(common)] if tree[n].joint and "gripper" not in tree[n].joint and "linkage" not in tree[n].joint]
            if len(moving) <= 2 and frozenset((a, b)) not in known:
                ElementTree.SubElement(root, "disable_collisions", link1=a, link2=b, reason="Adjacent")
    doc.write(path)


def built(name):
    return (OUT / name / "robot.urdf").exists() and (OUT / name / "gripper.json").exists()
