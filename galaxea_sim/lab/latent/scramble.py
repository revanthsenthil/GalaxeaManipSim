"""Takes the clue out of recordings made before 2026-12-28, in which the small random shifts of the objects told the answers (see tasks.py).

  python scramble.py runs/latent --out runs/latent-fresh          then variants.py, methods.py and compare.py on runs/latent-fresh

Every episode gets new shifts for the mat and both cubes: drawn as the simulator draws them (up to 1 cm each way), on their own, in place of
the old ones. Adding a second shift on top would not do, because the sum still tells part of the old one. What follows from a shift moves with
it: OWLv2's boxes, a hand at an object, a cube on the mat or in the hand. Otherwise the place where the hand puts the cube down would give the
old shift of the mat away. A hand at rest stays where it is, and one on its way moves in part.

Only places are changed (latent_owl@shared.npy and shared.npz). Pictures are linked as they are, so what encoders make of them still holds
the clue, as far as they see a centimeter. The turn of the objects is also as before; the input objects+touch does not contain it.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ORDER = ("red cube", "blue cube", "red mat")
SPREAD, AT = 0.01, 0.05   # m: the largest shift, and how near an object counts as being at it


def on_picture(p, camera=((0.95, -0.95, 0.75), (-0.10, 0.03, 0.05), 48)):
    """Shares u, v of the shared camera's picture at which points p [..., 3] are seen. The way back from variants.on_table."""
    eye, look, fov = np.array(camera[0]), np.array(camera[1]), np.tan(np.deg2rad(camera[2]) / 2)
    ahead = (look - eye) / np.linalg.norm(look - eye)
    right = np.cross(ahead, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    way = p - eye
    far = way @ ahead
    return np.stack([(way @ right / far / fov + 1) / 2, (1 - way @ np.cross(right, ahead) / far / fov) / 2], -1)


def nominal(first, robot):
    """Where the three objects would stand without any shift, from where they stood. Mat last."""
    from tasks import BESIDE, HOMES
    places = np.array(list((BESIDE if robot == "r1pro" else HOMES).values()))
    xm, xc = (-0.20, -0.25) if robot == "r1pro" else (0.08, -0.06)                      # from the middle of the table
    ys = [places[np.abs(places - y).argmin()] for y in first[:2, 1]]
    return np.array([[xc, ys[0]], [xc, ys[1]], [xm, 0.0]])


def between(at, anchors, change):
    """How much things at places at [time, 2] move, when the anchors [3, 2] move by change [3, 2]: all of it near one, a mix on the way."""
    far = np.linalg.norm(at[:, None] - anchors, axis=-1)
    w = 1 / np.maximum(far - AT, 1e-4) ** 2
    return (w / w.sum(1, keepdims=True)) @ change


def move(places, hands, change):
    """places [time, 3, 3] and hands [time, 22] of an episode, with the objects shifted by change [3, 2]. Gives new ones."""
    first, hands, places = places[0, :, :2], hands.reshape(-1, 2, 11).copy(), places.copy()
    tips = hands[..., 1:4].copy()
    delta = np.stack([between(places[:, i, :2], first, change) for i in range(3)], 1)
    delta[:, 2] = change[2]
    for a in range(2):
        if hands[0, a, 0] == 0:
            continue
        tip, away = tips[:, a], np.linalg.norm(tips[:, a] - tips[0, a], axis=1)
        far = np.linalg.norm(tip[:, None, :2] - first, axis=-1).min(1)
        part = away / (away + np.maximum(far - AT, 0) + 1e-9)
        part *= np.clip(away / 0.04, 0, 1) ** 2 * (3 - 2 * np.clip(away / 0.04, 0, 1))
        for i in range(2):                                                                # holds this cube: both move alike
            part[(places[:, i, 2] > places[0, i, 2] + 0.01) & (np.linalg.norm(places[:, i] - tip, axis=1) < 0.06)] = 1
        hands[:, a, 1:3] += between(tip[:, :2], first, change) * part[:, None]
    for i in range(2):                                                                    # a carried cube goes with its hand
        gap = np.linalg.norm(places[:, None, i] - tips, axis=-1)
        near = gap.argmin(1)
        held = (places[:, i, 2] > places[0, i, 2] + 0.01) & (gap.min(1) < 0.06)
        moved = (hands[..., 1:3] - tips[..., :2])[np.arange(len(tips)), near]
        delta[held, i] = moved[held]
    places[..., :2] += delta
    return places, hands.reshape(-1, 22)


def boxes(found, before, after, near=0.05):
    """OWLv2's boxes [time, things * 5], moved as the objects moved. A box that is not at its object is a mistake and stays."""
    found = found.reshape(len(found), -1, 5).astype(np.float32).copy()
    a, b = on_picture(before), on_picture(after)
    right = np.linalg.norm(found[:, :3, 1:3] - a, axis=-1) < near
    found[:, :3, 1:3] += np.where(right[..., None], b - a, 0)
    return found.reshape(len(found), -1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--together", action="store_true", help="the same new shifts for a task on every robot, as the simulator does it")
    args = p.parse_args()
    robots, n, wrong = sorted(d.name for d in args.folder.iterdir() if d.is_dir()), 0, []
    for path in sorted(args.folder.glob("*/*/facts.json")):
        ep, facts = path.parent, json.loads(path.read_text())
        if "objects" not in facts or not (ep / "latent_owl@shared.npy").exists():
            continue
        out = args.out / ep.parent.name / ep.name
        out.mkdir(parents=True, exist_ok=True)
        for f in ep.iterdir():
            if (f.name in ("facts.json", "video.mp4") or f.name.startswith("latent_") and "mem-" not in f.name and "+" not in f.name) and f.name != "latent_owl@shared.npy" and not (out / f.name).exists():
                (out / f.name).symlink_to(f.resolve())
        data = np.load(ep / "shared.npz")
        order = [facts["objects"].index(o) for o in ORDER]
        places, found = data["objects"][:, order], np.load(ep / "latent_owl@shared.npy")
        old = places[0, :, :2] - nominal(places[0], facts["robot"])
        assert np.abs(old).max() < 0.016, (ep, old)
        new = np.random.default_rng([77, 0 if args.together else robots.index(ep.parent.name), int(ep.name)]).uniform(-SPREAD, SPREAD, (3, 2))
        after, hands = move(places, data["hands"], new - old)
        moved = boxes(found, places, after)
        wrong.append(float((moved == found.reshape(moved.shape)).reshape(len(moved), -1, 5)[:, :3, 1].mean()))
        objects = data["objects"].copy()
        objects[:, order] = after
        np.savez_compressed(out / "shared.npz", steps=data["steps"], hands=hands.astype(np.float32), objects=objects.astype(np.float32), old=old, new=new)
        np.save(out / "latent_owl@shared.npy", moved)
        n += 1
    print(n, "episodes,", f"{100 * np.mean(wrong):.1f}% of the boxes were not at their object and stayed")


if __name__ == "__main__":
    main()
