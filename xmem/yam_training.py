"""Write G0.5's training settings for YAM pairs into a GalaxeaVLA checkout: configs/data/yam.yaml and configs/task/yam.yaml.

    cd GalaxeaVLA && .venv/bin/python <this file> --data DATASET_DIR [DATASET_DIR ...]
    then train with xmem/finetune.py
GalaxeaVLA has no YAM settings. These are its R1 Lite ones (same layout: 6 joints and a gripper per arm, three cameras) with
the data's own scaling numbers. Logs stay on this machine: the default sends them to an online account.
"""
import argparse
from pathlib import Path

import yaml


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", required=True)
    args = p.parse_args()
    configs = Path("configs")
    data = yaml.safe_load((configs / "data/r1lite.yaml").read_text())
    for part in ("processors", "embodiment_datasets"):
        data[part] = dict(bimanual_yam=data[part]["galaxea_r1lite"])
    ds = data["embodiment_datasets"]["bimanual_yam"]
    ds["embodiment_type"] = "bimanual_yam"
    ds["dataset_groups"] = [dict(weight=1.0, dataset_dirs=[str(Path(d).resolve()) for d in args.data])]
    for part in ("processors", "embodiment_datasets"):
        for image in data[part]["bimanual_yam"]["shape_meta"]["images"]:
            image["raw_shape"] = [3, 360, 640]
    (configs / "data/yam.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    task = yaml.safe_load((configs / "task/r1lite.yaml").read_text())
    task["defaults"] = [dict(d, **{"override /data": "yam"}) if isinstance(d, dict) and "override /data" in d else d for d in task["defaults"]]
    task["logger"] = dict(mode="offline")
    (configs / "task/yam.yaml").write_text("# @package _global_\n" + yaml.safe_dump(task, sort_keys=False))
    print("wrote configs/data/yam.yaml and configs/task/yam.yaml")


if __name__ == "__main__":
    main()
