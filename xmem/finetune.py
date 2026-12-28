"""Run GalaxeaVLA's scripts/finetune.py with the vision encoder on PyTorch's own attention.

FlashAttention-4 cannot train on GPUs before Hopper: on an A100 the first backward pass ends in "Unsupported compute
capability". Same fallback as serve_policy_5090.py. Write the YAM settings first (yam_training.py), then from GalaxeaVLA:
    PYTHONPATH=.:src torchrun --standalone --nproc-per-node 1 <this file> task=yam model.model_arch.attn_implementation=sdpa
"""
import runpy
import sys

sys.path[0] = "scripts"  # as when finetune.py is started itself: it has its own utils folder

import utils.metric  # noqa: E402, F401  (before g05's vision code, which adds a path with another utils)
import g05.models.g05.qwen35.vision as vision  # noqa: E402

vision._flash_attn_varlen = None
runpy.run_path("scripts/finetune.py", run_name="__main__")
