"""Pictures -> vectors, one file per episode: <episode>/latent_<model>.npy, a row per sample. Needs torch.

  python encode.py resnet18 runs/latent/*     ImageNet ResNet-18, 2x2 pooling, the room or head camera: what X-Mem's memory layers read
  G0.5: see g05_latents.py in xmem/, which needs GalaxeaVLA's environment.

To add a model, write a function (views.npz contents, facts) -> array [samples, size] and put it in MODELS.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch


def episodes(folders):
    return sorted(p.parent for f in map(Path, folders) for p in f.rglob("facts.json"))


def resnet18(views, facts, net=[]):
    import torchvision
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not net:
        full = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).eval().to(device)
        net.append(torch.nn.Sequential(*list(full.children())[:-2], torch.nn.AdaptiveAvgPool2d(2), torch.nn.Flatten()))
    x = torch.from_numpy(views["image_head"]).to(device).permute(0, 3, 1, 2).float() / 255
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[:, None, None]) / x.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    with torch.inference_mode():
        return torch.cat([net[0](b) for b in x.split(128)]).cpu().numpy()


MODELS = dict(resnet18=resnet18)

if __name__ == "__main__":
    name, folders = sys.argv[1], sys.argv[2:]
    for ep in episodes(folders):
        out = ep / f"latent_{name}.npy"
        if not out.exists():
            np.save(out, MODELS[name](np.load(ep / "views.npz"), json.loads((ep / "facts.json").read_text())).astype(np.float16))
    print("done", len(episodes(folders)))
