"""Turn demos from xmem/record_demos.py into the dataset G0.5's trainer reads (LeRobot v3). Step 2 of 2.

Uses the dataset writer inside GalaxeaVLA, so run it from there with its Python:
    cd GalaxeaVLA && PYTHONPATH=src .venv/bin/python <this file> --demos DIR --out DIR
Images are stored as JPEG pictures, not video, so training needs no ffmpeg.
"""
import argparse
import io
from pathlib import Path

import g05.data.lerobot.datasets.util_v3 as util
import g05.data.lerobot.lerobot_dataset_v3 as lerobot
import numpy as np
from PIL import Image

# GalaxeaVLA only reads datasets. Its copy of the writer is there, but the names it uses are not imported
for name in ("DEFAULT_EPISODES_PATH", "get_file_size_in_mb", "update_chunk_file_indices", "write_tasks"):
    setattr(lerobot, name, getattr(util, name))
lerobot.validate_frame = lambda frame, features: None  # its check needs a missing name too. The shapes are checked below
lerobot.write_image = lambda image, path: Image.fromarray(image).save(path, "JPEG", quality=95)

CAMERAS = dict(head="head_rgb", left_wrist="left_wrist_rgb", right_wrist="right_wrist_rgb")


def pictures(demo, camera):  # as in record_demos.py, which needs the simulator to import
    data, ends = demo[camera].tobytes(), demo[f"{camera}_ends"]
    return np.stack([np.asarray(Image.open(io.BytesIO(data[a:b]))) for a, b in zip([0, *ends[:-1]], ends)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="must not exist yet")
    args = p.parse_args()
    files = sorted(f for f in args.demos.glob("*.npz") if not f.name.endswith(".part.npz"))
    assert files, f"no demos in {args.demos}"
    first = dict(np.load(files[0]))
    first |= {k: pictures(first, k) for k in CAMERAS}
    dof = first["state"].shape[1] // 2 - 1
    parts = dict(left_arm=slice(0, dof), left_gripper=slice(dof, dof + 1), right_arm=slice(dof + 1, 2 * dof + 1),
                 right_gripper=slice(2 * dof + 1, 2 * dof + 2))
    features = {f"observation.images.{v}": dict(dtype="image", shape=first[k].shape[1:], names=["height", "width", "channel"])
                for k, v in CAMERAS.items()}
    for kind in ("observation.state", "action"):
        for name, s in parts.items():
            features[f"{kind}.{name}"] = dict(dtype="float32", shape=(s.stop - s.start,), names=None)
    data = lerobot.LeRobotDataset.create(repo_id=args.out.name, root=args.out, fps=int(first["fps"]), robot_type="bimanual_yam",
                                         features=features, use_videos=False)
    for f in files:
        d = dict(np.load(f))
        d |= {k: pictures(d, k) for k in CAMERAS}
        n = len(d["state"])
        assert d["state"].shape == d["action"].shape == (n, 2 * dof + 2) and all(d[k].shape == (n, *first[k].shape[1:]) for k in CAMERAS), f
        for t in range(n):
            frame = {f"observation.images.{v}": d[k][t] for k, v in CAMERAS.items()}
            for name, s in parts.items():
                frame[f"observation.state.{name}"], frame[f"action.{name}"] = d["state"][t, s], d["action"][t, s]
            data.add_frame(dict(frame, task=str(d["task"][t])))
        # Galaxea's own columns: the overall task (here the same as the step's) and quality marks (not used when reading)
        data.meta.save_episode_tasks(sorted(set(map(str, d["task"]))))
        data.episode_buffer["coarse_task_index"] = [np.int64(data.meta.get_task_index(str(task))) for task in d["task"]]
        data.episode_buffer["coarse_quality_index"] = data.episode_buffer["quality_index"] = [np.int64(0)] * n
        data.save_episode()
        print(f"{f.name}: {len(d['state'])} steps", flush=True)
    data.finalize()
    print(f"{args.out}: {data.meta.total_episodes} demos, {data.meta.total_frames} steps")


if __name__ == "__main__":
    main()
