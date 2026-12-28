"""Scene files: which robot, table, objects, instruction and mid-episode events. Plain YAML, see scenes/."""
import copy
from pathlib import Path

import numpy as np
import yaml

from .robots import SPECS

SCENES_DIR = Path(__file__).with_name("scenes")
DEFAULTS = dict(name="empty", robot="r1lite", table="oak", instruction="", objects=[], randomize=dict(xy=0.0, yaw=0.0),
                events=[], stand={}, view=None)  # stand: where a robot with a moving body starts, e.g. {x: -0.14}. view: [camera, looks at, degrees], from the table's middle
EVENT_ACTIONS = ("remove", "move", "show")


def list_scenes():
    return sorted(p.stem for p in SCENES_DIR.glob("*.yaml"))


def load_scene(name):
    """A scene by name, by path to a .yaml file, or "kitting:<scene>:<layout>" for one of the shared kitting layouts."""
    if isinstance(name, dict):
        return validate(name)
    name = str(name)
    if name.startswith("kitting:"):
        return _kitting_scene(name)
    path = Path(name) if name.endswith((".yaml", ".yml")) else SCENES_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no scene '{name}'. Available: {', '.join(list_scenes())}, kitting:<0-9>:<0-4>, or a .yaml path")
    return validate(yaml.safe_load(path.read_text()))


def validate(data):
    unknown = set(data) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown scene fields: {', '.join(sorted(unknown))}. Allowed: {', '.join(DEFAULTS)}")
    scene = copy.deepcopy(DEFAULTS)
    scene.update(copy.deepcopy(data))
    if scene["robot"] not in SPECS:
        raise ValueError(f"robot must be one of {', '.join(SPECS)}, not {scene['robot']}")
    scene["randomize"] = {**DEFAULTS["randomize"], **(scene["randomize"] or {})}
    for o in scene["objects"]:
        if True in o:  # YAML reads a bare "on:" as true
            o["on"] = o.pop(True)
        missing = {"id", "x", "y"} - set(o)
        if missing:
            raise ValueError(f"scene object {o} is missing {', '.join(sorted(missing))}")
        if "area" in o and (np.size(o["area"]) != 4 or o["area"][0] > o["area"][1] or o["area"][2] > o["area"][3]):
            raise ValueError("area must be [x from, x to, y from, y to]")
    if scene["stand"] and set(scene["stand"]) - set(SPECS[scene["robot"]].body_fields):
        raise ValueError(f"stand can only have {', '.join(SPECS[scene['robot']].body_fields) or 'nothing'} for {scene['robot']}")
    if scene["view"] is not None and [np.size(v) for v in scene["view"]] != [3, 3, 1]:
        raise ValueError("view must be [[x, y, z], [x, y, z], degrees]")
    names = [o.get("name") for o in scene["objects"] if o.get("name")]
    if len(names) != len(set(names)):
        raise ValueError("two scene objects have the same name")
    for e in scene["events"]:
        if e.get("do") not in EVENT_ACTIONS or "object" not in e or not ({"step", "after_goal"} & set(e)):
            raise ValueError(f"event {e} needs object, do ({', '.join(EVENT_ACTIONS)}), and step or after_goal")
        if e["do"] != "remove" and not {"x", "y"} <= set(e):
            raise ValueError(f"event {e} needs x and y")
    return scene


def save_scene(scene, name):
    from .catalog import slug
    path = SCENES_DIR / f"{slug(name)}.yaml"
    path.write_text(yaml.safe_dump({**validate(scene), "name": slug(name)}, sort_keys=False))
    return path


def _kitting_scene(name):
    from galaxea_sim.envs.robotwin.kitting import LAYOUTS
    from .catalog import slug
    try:
        _, scene, layout = name.split(":")
        items = LAYOUTS[scene][int(layout)]
    except (ValueError, KeyError, IndexError):
        raise FileNotFoundError(f"no kitting layout '{name}'. Use kitting:<0-9>:<0-4>") from None
    container = items[0]["name"]
    return validate(dict(
        name=name.replace(":", "_"), instruction=f"put everything in the {container}",
        objects=[dict(id=slug(i["name"]), name=i["name"], x=i["x"], y=i["y"], yaw=i["yaw"] * 57.29578,
                      fixed=i["kind"] == "container") for i in items]))  # KittingEnv's containers do not move either
