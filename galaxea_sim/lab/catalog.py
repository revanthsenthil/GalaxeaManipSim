"""Objects that can be put in a lab scene: built-in shapes, the RoboTwin kitting meshes, and your own mesh files.

Add your own with `python -m galaxea_sim.lab import-mesh mug.glb --mass 0.3`, or in the studio. Each one becomes a
folder in xmem/objects/ (visual.glb, collision.glb, object.yaml) that you can edit or commit.

Masses and frictions are estimates for typical household objects, not measurements.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from galaxea_sim import ASSETS_DIR
from galaxea_sim.envs.robotwin.kitting import BOXY, CONTAINERS, MODELS_DIR, ROUND

USER_DIR = Path(__file__).resolve().parents[2] / "xmem" / "objects"


@dataclass
class ObjectSpec:
    id: str
    name: str                      # what instructions call it
    kind: str = "object"           # object (graspable), container, tray (has slots), surface, prop
    shape: str = "box"             # box, cylinder, sphere, tray, card, cover, stand, robotwin2, mesh, parts (see _part_things)
    size: tuple = (0.04, 0.04, 0.04)  # upright bounding box (x, y, z), m. Filled in from the mesh for mesh shapes
    mass: float = 0.05             # kg
    friction: float = 0.6
    restitution: float = 0.05
    color: tuple = (0.8, 0.8, 0.8)
    roughness: float = 0.5
    metallic: float = 0.0
    model: str = ""                # robotwin2: model name. mesh: folder
    variant: int = 0
    slots: tuple = ()
    text: str = ""
    extra: dict = field(default_factory=dict)


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower().replace("'", "")).strip("_")


COLORS = dict(red=(0.72, 0.03, 0.03), orange=(0.90, 0.28, 0.02), yellow=(0.88, 0.62, 0.03), green=(0.05, 0.38, 0.10),
              blue=(0.02, 0.12, 0.55), purple=(0.25, 0.05, 0.42), white=(0.85, 0.85, 0.83), black=(0.02, 0.02, 0.02))
MASSES = {"orange bin": 0.35, "orange shoe box": 0.30, "yellow basket": 0.25, "white box": 0.30, "Rubik's cube": 0.10,
          "wooden block": 0.12, "red tea box": 0.08, "teal tea box": 0.08, "white coffee box": 0.20, "red can": 0.35,
          "white can": 0.35, "brown can": 0.35, "sauce jar": 0.25, "blue pen cup": 0.12, "yellow bottle": 0.20}


def _part_things():
    """Things built from boxes, given as (center, size, color) in a frame on the table under the thing, x away from the robot.

    extra: parts: the boxes that move or are picked up. center: the middle of its own box (size), which for a container is
    where things go in. Optional: opening: the hole of a holder (x, y). joint: slide (it comes out along -x) or turn (about
    the vertical), with the range in m or rad and the force (N or Nm) that friction takes. shell: the boxes that stand still
    around a jointed part, and shell_size. handle: center and size of what the fingers hold."""
    wood, pale, steel, dark = (0.42, 0.26, 0.13), (0.72, 0.58, 0.40), (0.55, 0.56, 0.58), (0.10, 0.22, 0.30)

    def box(x, y, z0, dx, dy, h, wall, floor, color):  # open at the top
        return [((x, y, z0 + floor / 2), (dx, dy, floor), color),
                *(((x + s * (dx - wall) / 2, y, z0 + h / 2), (wall, dy, h), color) for s in (-1, 1)),
                *(((x, y + s * (dy - wall) / 2, z0 + h / 2), (dx - 2 * wall, wall, h), color) for s in (-1, 1))]
    # drawer: 14 x 16 cm inside a 16 x 20 cm cabinet, low enough for a hand from above to hold the upright handle
    tray = box(-0.008, 0, 0.0055, 0.14, 0.17, 0.047, 0.006, 0.005, pale)
    grip = [((-0.103, 0, 0.045), (0.050, 0.014, 0.014), steel), ((-0.134, 0, 0.0575), (0.020, 0.034, 0.055), steel)]
    shell = [((0, 0, 0.061), (0.16, 0.20, 0.008), wood), ((0, 0, 0.0015), (0.16, 0.20, 0.003), wood), ((0.077, 0, 0.0305), (0.006, 0.20, 0.053), wood),
             *(((0, s * 0.095, 0.0305), (0.16, 0.010, 0.053), wood) for s in (-1, 1))]
    # knob: an upright bar on a spindle, over a square base with a white mark at zero. Its own box is the bar and the spindle, down to the table
    bar = [((0, 0, 0.0345), (0.014, 0.014, 0.021), steel), ((0, 0, 0.0725), (0.056, 0.018, 0.055), COLORS["orange"]), ((-0.024, 0, 0.1005), (0.008, 0.018, 0.001), COLORS["white"])]
    base = [((0, 0, 0.011), (0.10, 0.10, 0.022), dark), ((-0.042, 0, 0.0223), (0.014, 0.005, 0.0006), COLORS["white"])]
    rim, hole = 0.09, 0.036
    side = (rim - hole) / 2
    block = [((0, 0, 0.0025), (rim, rim, 0.005), dark), *(((s * (hole + side) / 2, 0, 0.0245), (side, rim, 0.039), dark) for s in (-1, 1)),
             *(((0, s * (hole + side) / 2, 0.0245), (hole, side, 0.039), dark) for s in (-1, 1))]
    return [
        ObjectSpec("drawer", "drawer", kind="container", shape="parts", size=(0.14, 0.17, 0.047), mass=0.4, friction=0.4, roughness=0.55,
                   extra=dict(parts=tray + grip, center=(-0.008, 0, 0.029), shell=shell, shell_size=(0.16, 0.20, 0.065), handle=((-0.134, 0, 0.0575), (0.020, 0.034, 0.055)),
                              joint=dict(kind="slide", low=0.0, high=0.12, friction=3.0))),
        ObjectSpec("knob", "knob", kind="prop", shape="parts", size=(0.056, 0.018, 0.100), mass=0.08,
                   extra=dict(parts=bar, center=(0, 0, 0.050), shell=base, shell_size=(0.10, 0.10, 0.022), handle=((0, 0, 0.0725), (0.056, 0.018, 0.055)),
                              joint=dict(kind="turn", low=-2.6, high=2.6, friction=0.05))),
        ObjectSpec("holder", "holder", kind="container", shape="parts", size=(rim, rim, 0.044), mass=0.6, friction=0.4, extra=dict(parts=block, center=(0, 0, 0.022), opening=(hole, hole))),
        ObjectSpec("mixing_bowl", "mixing bowl", kind="container", shape="parts", size=(0.16, 0.16, 0.05), mass=0.5,
                   extra=dict(parts=box(0, 0, 0, 0.16, 0.16, 0.05, 0.006, 0.006, (0.80, 0.80, 0.78)), center=(0, 0, 0.025))),
        ObjectSpec("wooden_peg", "wooden peg", shape="cylinder", size=(0.030, 0.030, 0.105), mass=0.07, color=pale, roughness=0.6),
        ObjectSpec("standing_block", "standing block", size=(0.032, 0.05, 0.12), mass=0.12, color=COLORS["purple"]),
        *(ObjectSpec(f"small_{c}_block", f"small {c} block", size=(0.024,) * 3, mass=0.012, color=COLORS[c]) for c in ("red", "blue", "green"))]


def _builtin():
    out = []
    for color, rgb in COLORS.items():
        if color not in ("white", "black"):
            out.append(ObjectSpec(f"{color}_cube", f"{color} cube", color=rgb, mass=0.05, roughness=0.42))
    out += [
        ObjectSpec("steel_cube", "steel cube", mass=0.50, friction=0.35, color=(0.62, 0.62, 0.64), roughness=0.25, metallic=1.0),
        ObjectSpec("tennis_ball", "tennis ball", shape="sphere", size=(0.066,) * 3, mass=0.058, friction=0.7,
                   restitution=0.7, color=(0.62, 0.78, 0.08), roughness=0.95),
        ObjectSpec("wooden_cylinder", "wooden cylinder", shape="cylinder", size=(0.045, 0.045, 0.08), mass=0.09,
                   color=(0.55, 0.33, 0.15), roughness=0.6),
        ObjectSpec("slot_tray", "tray", kind="tray", shape="tray", size=(0.12, 0.33, 0.012), mass=0.9, friction=0.7,
                   color=(0.16, 0.17, 0.19), roughness=0.55, slots=("A", "B", "C")),
        ObjectSpec("order_card", "order card", kind="prop", shape="card", size=(0.02, 0.16, 0.11), mass=0.05,
                   color=COLORS["white"], roughness=0.8, text="ORDER"),
        # furniture beside or on the table, and long things that need two hands
        ObjectSpec("low_stool", "low stool", kind="surface", shape="stand", size=(0.34, 0.34, 0.42), mass=5.0, color=(0.10, 0.22, 0.30)),
        ObjectSpec("side_table", "side table", kind="surface", shape="stand", size=(0.34, 0.34, 0.78), mass=8.0, color=(0.10, 0.22, 0.30)),
        ObjectSpec("rack", "rack", kind="surface", size=(0.12, 0.62, 0.06), mass=2.0, color=(0.10, 0.22, 0.30)),
        ObjectSpec("red_mat", "red mat", kind="surface", size=(0.18, 0.26, 0.008), mass=0.3, color=(0.45, 0.05, 0.05), roughness=0.9),
        ObjectSpec("wooden_beam", "wooden beam", size=(0.036, 0.54, 0.036), mass=0.5, friction=0.7, color=(0.60, 0.38, 0.18), roughness=0.6),
        ObjectSpec("yellow_baton", "yellow baton", size=(0.028, 0.24, 0.028), mass=0.08, friction=0.7, color=COLORS["yellow"]),
        ObjectSpec("cover", "cover", kind="prop", shape="cover", size=(0.09, 0.09, 0.075), mass=0.10,
                   color=(0.30, 0.31, 0.34), roughness=0.5),
    ]
    out += _part_things()
    for kind, items in (("container", CONTAINERS), ("object", BOXY), ("object", ROUND)):
        for model, variant, name in items:
            if model != "cube":
                out.append(ObjectSpec(slug(name), name, kind=kind, shape="robotwin2", model=model, variant=variant,
                                      mass=MASSES.get(name, 0.2), friction=0.5))
    return out


def _user():
    out = []
    for path in sorted(USER_DIR.glob("*/object.yaml")):
        data = yaml.safe_load(path.read_text())
        data["size"] = tuple(data["size"])
        out.append(ObjectSpec(**{**data, "id": path.parent.name, "shape": "mesh", "model": str(path.parent)}))
    return out


def catalog():
    """All available objects by id. RoboTwin objects are listed only once their meshes are downloaded."""
    specs = {}
    for s in _builtin() + _user():
        if s.shape == "robotwin2":
            data = MODELS_DIR / s.model / f"model_data{s.variant}.json"
            if not data.exists() or not (MODELS_DIR / s.model / "visual" / f"base{s.variant}.glb").exists():
                continue
        specs[s.id] = s
    return specs


def get(object_id):
    specs = catalog()
    if object_id not in specs:
        raise KeyError(f"unknown object '{object_id}'. Available: {', '.join(specs)}")
    return specs[object_id]


def import_mesh(path, name=None, mass=0.2, height=None, up=None, kind="object", friction=0.6, units=None, out_dir=None):
    """Turn a mesh file (.glb .gltf .obj .stl .ply) into a catalog object. Returns its ObjectSpec.

    height: scale the object to this height (m). units: "m", "cm" or "mm". Without either, the mesh is taken to be in
    metres and must come out between 5 mm and 1 m. up: the mesh's up axis, "y" (default for glTF) or "z".
    Collisions are a convex decomposition, so a mug or bowl stays hollow."""
    import coacd
    import trimesh
    path = Path(path)
    name = name or path.stem.replace("_", " ").replace("-", " ")
    object_id = slug(name)
    if not object_id:
        raise ValueError("give the object a name with letters or digits")
    if object_id in {s.id for s in _builtin()}:
        raise ValueError(f"'{name}' is a built-in object. Choose another name")
    if kind not in ("object", "container"):
        raise ValueError("kind must be object or container")
    if not 0 < mass <= 50:
        raise ValueError("mass must be between 0 and 50 kg")
    scene = trimesh.load(path, force="scene")
    if not scene.geometry:
        raise ValueError(f"{path.name} has no mesh in it")
    up = up or ("y" if path.suffix.lower() in (".glb", ".gltf") else "z")
    if up == "y":
        scene.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    scale = dict(m=1.0, cm=0.01, mm=0.001)[units or "m"]
    if height:
        scale = height / scene.extents[2]
    scene.apply_scale(scale)
    if not 0.005 < max(scene.extents) < 1.0:
        raise ValueError(f"{path.name} would be {max(scene.extents):.4g} m across. Give its height, or units (m, cm, mm)")
    scene.apply_translation(-scene.bounds.mean(axis=0))
    solid = scene.to_geometry() if hasattr(scene, "to_geometry") else scene.dump(concatenate=True)
    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(solid.vertices, solid.faces), threshold=0.05, max_convex_hull=32, seed=0,
                             preprocess_resolution=40, resolution=1000, mcts_iterations=60, mcts_nodes=12, mcts_max_depth=2)
    hulls = trimesh.Scene([trimesh.Trimesh(v, f).convex_hull for v, f in parts])
    folder = Path(out_dir or USER_DIR) / object_id
    folder.mkdir(parents=True, exist_ok=True)
    scene.export(folder / "visual.glb")
    hulls.export(folder / "collision.glb")
    data = dict(name=name, kind=kind, size=[round(float(x), 5) for x in scene.extents], mass=float(mass),
                friction=float(friction), restitution=0.05, extra=dict(source=path.name, convex_parts=len(parts)))
    (folder / "object.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return ObjectSpec(**{**data, "size": tuple(data["size"]), "id": object_id, "shape": "mesh", "model": str(folder)})
