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


def add_yam(cfg, name):
    """g05-base was trained on YAM pairs and has their scaling numbers, but its published config leaves their settings out.
    They have the R1 Lite's layout (6 joints and a gripper per arm, one camera above and one on each wrist), so use its settings.
    That the training used the same kind of scaling as for the R1 Lite is an assumption."""
    if name == "bimanual_yam" and name not in cfg.data.embodiment_datasets:
        OmegaConf.set_struct(cfg, False)
        for part in (cfg.data.embodiment_datasets, cfg.data.processors):
            part[name] = copy.deepcopy(part["galaxea_r1lite"])
        cfg.data.embodiment_datasets[name].embodiment_type = name
    filter_embodiment(cfg, name)


serve_policy.filter_embodiment = add_yam

SERVED = 16  # of a plan's 32 actions, how many are carried out
PLANS, BATCH = int(os.environ.get("G05_PLANS", 1)), 4  # BATCH: drawn at once


class KeenInferencer(serve_policy.PolicyInferencer):
    """Draws up to G05_PLANS plans and takes the first one that moves something. YAM recordings start with a pause, and G0.5
    copies it: most of its plans from a standstill are to stay there, and then nothing ever changes. Needs the flow head."""

    def infer(self, samples):
        if PLANS == 1 or len(samples) != 1:
            return super().infer(samples)
        for drawn in range(0, PLANS, BATCH):
            plans = super().infer([copy.deepcopy(samples[0]) for _ in range(BATCH)])  # copies: G0.5 scales its input in place
            for i, plan in enumerate(plans):
                if any(np.ptp(np.asarray(v, float).reshape(-1, np.shape(v)[-1])[:SERVED], axis=0).max() > (0.1 if "gripper" in k else 0.04)
                       for k, v in plan.items() if k.endswith(("_arm", "_gripper"))):
                    serve_policy.logger.info("plan %d moves", drawn + i + 1)
                    return [plan]
        serve_policy.logger.info("none of %d plans moves", drawn + BATCH)
        return plans[:1]


serve_policy.PolicyInferencer = KeenInferencer

if __name__ == "__main__":
    serve_policy.main()
