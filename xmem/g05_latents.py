"""G0.5's hidden vectors for recorded episodes: <episode>/latent_g05.npy and latent_g05_mid.npy, a row per sample.

Loads G0.5 the way serve_policy_5090.py does, gives it each sample's pictures, robot state and the task's sentence, and stops
after the language layers: the mean over all tokens of the last layer, and of the middle one. No actions are made.
G0.5 has room for six pictures of history per camera, but its server fills all six with the current one, and so does this.
What it holds about the past can then only come from the current pictures.

    cd GalaxeaVLA; G05_EPISODES="runs/latent/yam" PYTHONPATH=src:scripts .venv/bin/python <this repo>/xmem/g05_latents.py \
        --ckpt_path checkpoints/g05-base/checkpoints/model_state_dict.pt eval_embodiment=bimanual_yam model.model_arch.attn_implementation=sdpa \
        model.model_arch.discrete_action=false model.model_arch.continuous_action=true model.model_arch.predict_cot=false
"""
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import serve_policy_5090  # noqa: F401  its fixes for this GPU
import serve_policy
import torch

ROBOT = dict(yam="bimanual_yam", r1lite="galaxea_r1lite", ur5="robomindv2_UR5")
SAY = "tap the cubes, put one on the mat, then put it back where it was"
BATCH = 8


class Enough(Exception):
    pass


async def encode(handler, policy, processor, host, port, *, device="cuda", action_steps=16):
    from g05.models.g05.inferencer import PolicyInferencer
    from g05.models.g05.qwen35.mixture_qwen35 import MixtureDecoderLayerQwen35
    groups = defaultdict(list)
    for name, m in policy.named_modules():
        if isinstance(m, MixtureDecoderLayerQwen35):
            groups[name.rsplit(".", 1)[0]].append(m)
    size = lambda layers: sum(p.numel() for p in layers[0].parameters())  # noqa: E731
    name, layers = max(groups.items(), key=lambda kv: size(kv[1]))  # the language part is the larger one
    print("layers of", name, len(layers), "out of", {k: (len(v), size(v)) for k, v in groups.items()}, flush=True)
    got = {}

    def keep(key, stop):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            got[key] = hidden.float().mean(1).cpu().numpy()
            if stop:
                raise Enough
        return hook
    layers[len(layers) // 2].register_forward_hook(keep("g05_mid", False))
    layers[-1].register_forward_hook(keep("g05", True))
    model = PolicyInferencer(policy, processor, device=device)
    for path in sorted(p for f in os.environ["G05_EPISODES"].split() for p in Path(f).rglob("facts.json"))[::-1 if os.environ.get("G05_BACKWARDS") else 1]:
        ep, facts = path.parent, json.loads(path.read_text())
        if (ep / "latent_g05.npy").exists():
            continue
        z, out = np.load(ep / "views.npz"), defaultdict(list)
        z = {k: z[k] for k in z.files}
        images = dict(head_rgb="head", left_wrist_rgb="left_hand", right_wrist_rgb="right_hand")
        obs = [dict(images={k: np.ascontiguousarray(z[f"image_{c}"][i].transpose(2, 0, 1)) for k, c in images.items()},
                    state={k[4:]: v[i].copy() for k, v in z.items() if k.startswith("g05_")}, task=facts["task"] or SAY,
                    embodiment_type=ROBOT[facts["robot"]], **({} if facts["robot"] == "r1lite" else dict(frequency=15 if facts["robot"] == "ur5" else 30)))
               for i in range(len(z["steps"]))]
        for i in range(0, len(obs), BATCH):
            with torch.inference_mode():
                try:
                    model.infer([serve_policy.build_obs_dict(o, processor) for o in obs[i:i + BATCH]])
                    raise RuntimeError("the last layer was never reached")
                except Enough:
                    pass
            for k, v in got.items():
                assert len(v) == len(obs[i:i + BATCH]), (k, v.shape)
                out[k].append(v)
        for k, v in out.items():
            np.save(ep / f"latent_{k}.npy", np.concatenate(v).astype(np.float32))
        print(ep, {k: np.concatenate(v).shape for k, v in out.items()}, flush=True)


serve_policy.serve = encode
if __name__ == "__main__":
    serve_policy.main()
