"""Run GalaxeaVLA's scripts/serve_policy.py with the vision encoder on PyTorch SDPA.

FlashAttention-4 (flash_attn.cute) fails to build kernels on RTX 5090 (sm_120) with
"Operation creation failed", and qwen35/vision.py uses it whenever it imports, ignoring
attn_implementation. Clearing its hook makes vision.py take its SDPA fallback.

Run from GalaxeaVLA with the same arguments as serve_policy.py (see xmem/README.md):
    cd GalaxeaVLA
    PYTHONPATH=src:scripts .venv/bin/python ../GalaxeaManipSim/xmem/serve_policy_5090.py \
        --ckpt_path checkpoints/g05-base/checkpoints/model_state_dict.pt --host 127.0.0.1 --port 8765 \
        eval_embodiment=galaxea_r1lite model.model_arch.attn_implementation=sdpa
"""
import copy
import os

import g05.models.g05.qwen35.vision as vision
import numpy as np
from omegaconf import OmegaConf

vision._flash_attn_varlen = None

import serve_policy  # noqa: E402

filter_embodiment = serve_policy.filter_embodiment


# robot -> the R1 robot with the same layout (6 or 7 joints and a gripper per arm, three cameras), and whether G0.5 plans the arms
# as offsets from where they are. The published scaling numbers show the second: offsets average zero, positions do not.
LIKE = dict(bimanual_yam=("galaxea_r1lite", True), robomindv2_UR5=("galaxea_r1lite", True), robocoin_galbot_g1=("galaxea_r1pro", True),
            robomindv2_Tienkung_gripper=("galaxea_r1pro", True), robocoin_agibot_g1=("galaxea_r1pro", False),
            agibot_beta_agibot_gripper=("galaxea_r1pro", True))


def bridge(like):
    """Settings for the WidowX of the Bridge data, in the form the scaling numbers have: the hand's pose with its rotation as six
    numbers, planned relative to where the hand is. One room camera, no wrist cameras (black pictures)."""
    part, pose = copy.deepcopy(like), "right_ee_pose"
    for kind, prefix in (("action", "action."), ("state", "observation.state.")):
        part.shape_meta[kind] = [dict(key=k, lerobot_key=prefix + k, start_index=0, raw_shape=raw, shape=n, time_offset=0)
                                 for k, raw, n in ((pose, 7, 9), ("right_gripper", 1, 1))]
    for image, key in zip(part.shape_meta.images, ("image", "dummy_wrist_left", "dummy_wrist_right")):
        image.key = key
    if "action_state_transforms" in part:
        transforms = "g05.data_processor.transforms."
        part.action_state_transforms = [
            dict(_target_=transforms + "relative_action.RelativePoseTransform", keys=[pose]),
            dict(_target_=transforms + "rotation.PoseRotationTransform", rotation_type="rotation_6d", category_keys=dict(action=[pose], state=[pose]))]
        part.action_filter = dict(_target_=transforms + "action_filter.DummyActionFilter")
        part.norm_exception_mode = {kind: dict(right_gripper="q01/q99") for kind in ("action", "state")}
        for when in ("train_transforms", "val_transforms"):
            one = part[when]["head_rgb"]
            part[when] = {image.key: copy.deepcopy(one) for image in part.shape_meta.images}
    return part


def add_robot(cfg, name):
    """g05-base was trained on these robots and has their scaling numbers, but its published config leaves their settings out.
    Use those of the R1 robot with the same layout. That the training used the same kind of scaling is an assumption."""
    if name == "Bridge" and name not in cfg.data.embodiment_datasets:
        OmegaConf.set_struct(cfg, False)
        for part in (cfg.data.embodiment_datasets, cfg.data.processors):
            part[name] = bridge(part["galaxea_r1lite"])
        cfg.data.embodiment_datasets[name].embodiment_type = name
    if name in LIKE and name not in cfg.data.embodiment_datasets:
        OmegaConf.set_struct(cfg, False)
        like, offsets = LIKE[name]
        for part in (cfg.data.embodiment_datasets, cfg.data.processors):
            part[name] = copy.deepcopy(part[like])
        cfg.data.embodiment_datasets[name].embodiment_type = name
        if not offsets:
            cfg.data.processors[name].action_state_transforms = []
    filter_embodiment(cfg, name)


serve_policy.filter_embodiment = add_robot

SERVED = 16  # of a plan's 32 actions, how many are carried out
PLANS, BATCH = int(os.environ.get("G05_PLANS", 1)), 4  # BATCH: drawn at once


class KeenInferencer(serve_policy.PolicyInferencer):
    """Draws up to G05_PLANS plans and takes the first one that moves something. YAM recordings start with a pause, and G0.5
    copies it: most of its plans from a standstill are to stay there, and then nothing ever changes. Needs the flow head."""

    def infer(self, samples):
        if PLANS == 1 or len(samples) != 1:
            return super().infer(samples)
        moved = dict(arm=0.04, gripper=0.1, ee_pose=0.02)  # rad, share of the opening, m
        for drawn in range(0, PLANS, BATCH):
            plans = super().infer([copy.deepcopy(samples[0]) for _ in range(BATCH)])  # copies: G0.5 scales its input in place
            for i, plan in enumerate(plans):
                if any(np.ptp(np.asarray(v, float).reshape(-1, np.shape(v)[-1])[:SERVED], axis=0).max() > moved[k.split("_", 1)[1]]
                       for k, v in plan.items() if k.split("_", 1)[1] in moved):
                    serve_policy.logger.info("plan %d moves", drawn + i + 1)
                    return [plan]
        serve_policy.logger.info("none of %d plans moves", drawn + BATCH)
        return plans[:1]


serve_policy.PolicyInferencer = KeenInferencer

if __name__ == "__main__":
    serve_policy.main()
