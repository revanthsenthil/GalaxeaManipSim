"""Pictures -> vectors, one file per episode: <episode>/latent_<model>.npy, a row per sample. Needs torch.

  python encode.py resnet18 runs/latent                     the robot's own head camera: what X-Mem's memory layers read
  python encode.py resnet18@shared runs/latent              the camera that is the same for all robots (shared.npz)
  python encode.py openvla@shared runs/latent --weights DIR another model. DIR: its downloaded weights

The language models (openvla, smolvla, pi05, qwen3vl) see the picture and the task's sentence. Kept is what their middle layer
makes of the picture, averaged over its four quarters, like the ResNet's. G0.5: xmem/g05_latents.py.
owl finds things by name instead: for each of THINGS a score and a box, so its vector means the same on every robot.
To add a model, write a function weights folder -> (pictures [n, 224, 224, 3] uint8, sentence) -> array [n, size].
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

THINGS = ("a red cube", "a blue cube", "a red mat", "a robot gripper")
IMAGENET, HALF = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)), ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
DEVICE, HALFWAY = "cuda" if torch.cuda.is_available() else "cpu", torch.bfloat16


def pixels(x, scale, size=224):
    x = torch.from_numpy(x).to(DEVICE).permute(0, 3, 1, 2).float() / 255
    if size != x.shape[-1]:
        x = F.interpolate(x, (size, size), mode="bicubic", antialias=True).clamp(0, 1)
    mean, sd = (x.new_tensor(v)[:, None, None] for v in scale)
    return (x - mean) / sd


def quarters(tokens):
    """[n, side * side, size] picture tokens -> the mean of each quarter of the picture, [n, 4 * size]."""
    n, count, size = tokens.shape
    side = math.isqrt(count)
    assert side * side == count, count
    return F.adaptive_avg_pool2d(tokens.float().transpose(1, 2).reshape(n, size, side, side), 2).flatten(1).cpu().numpy()


def weights_of(folder, prefix, dtype=None, only=lambda k: True):
    from safetensors import safe_open
    out = {}
    for file in sorted(Path(folder).glob("*.safetensors")):
        with safe_open(file, "pt") as f:
            for k in f.keys():
                if k.startswith(prefix) and only(k):
                    out[k[len(prefix):]] = f.get_tensor(k).to(dtype or torch.float32)
    assert out, (folder, prefix)
    return out


def filled(net, weights):
    """Puts the weights in and stops if one is missing: a silent random layer would spoil the comparison."""
    missing, extra = net.load_state_dict(weights, strict=False, assign=True)
    missing = [k for k in missing if "lm_head" not in k and "rotary" not in k and "position_ids" not in k]
    assert not missing, missing[:8]
    if extra:
        print("not used:", len(extra), extra[:4])
    return net.to(DEVICE).eval()


def resnet18(folder):
    import torchvision
    full = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).eval().to(DEVICE)
    net = torch.nn.Sequential(*list(full.children())[:-2], torch.nn.AdaptiveAvgPool2d(2), torch.nn.Flatten())
    return lambda x, say: net(pixels(x, IMAGENET)).cpu().numpy()


def _openvla_eyes(folder):
    import timm
    make = lambda name: timm.create_model(name, pretrained=False, num_classes=0, img_size=224)  # noqa: E731
    dino, siglip = make("vit_large_patch14_reg4_dinov2.lvd142m"), make("vit_so400m_patch14_siglip_224")
    fix = lambda w: {k.replace("scale_factor", "gamma"): v for k, v in w.items()}  # noqa: E731
    filled(dino, fix(weights_of(folder, "vision_backbone.featurizer.")))
    filled(siglip, fix(weights_of(folder, "vision_backbone.fused_featurizer.")))
    dino.to(HALFWAY), siglip.to(HALFWAY)
    second_last = lambda net, x: net.get_intermediate_layers(x.to(HALFWAY), n={len(net.blocks) - 2})[0]  # noqa: E731
    return lambda x: torch.cat([second_last(dino, pixels(x, IMAGENET)), second_last(siglip, pixels(x, HALF))], -1)


def dinosiglip(folder):
    eyes = _openvla_eyes(folder)
    return lambda x, say: quarters(eyes(x))


def openvla(folder):
    from tokenizers import Tokenizer
    from transformers import LlamaConfig, LlamaModel
    eyes, half = _openvla_eyes(folder), 16
    with torch.device("meta"):
        text = LlamaModel(LlamaConfig(vocab_size=32064, hidden_size=4096, intermediate_size=11008, num_hidden_layers=half, num_attention_heads=32, rms_norm_eps=1e-6))
    keep = lambda k: ".layers." not in k or int(k.split(".layers.")[1].split(".")[0]) < half  # noqa: E731
    text.load_state_dict(weights_of(folder, "language_model.model.", HALFWAY, keep), strict=False, assign=True)
    if hasattr(text, "rotary_emb"):  # its table is computed, not stored, so it is still empty
        text.rotary_emb = type(text.rotary_emb)(config=text.config)
    else:
        for layer in text.layers:  # older transformers
            layer.self_attn.rotary_emb = type(layer.self_attn.rotary_emb)(128, max_position_embeddings=2048, base=10000.0)
    text.to(DEVICE).eval()
    assert not any(p.is_meta for p in text.parameters())
    p = {k: v.to(DEVICE, HALFWAY) for k, v in weights_of(folder, "projector.").items()}
    linear = lambda x, i: F.linear(x, p[f"fc{i}.weight"], p[f"fc{i}.bias"])  # noqa: E731
    words = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))

    def run(x, say):
        seen = linear(F.gelu(linear(F.gelu(linear(eyes(x), 1)), 2)), 3)
        ids = torch.tensor(words.encode(f"In: What action should the robot take to {say}?\nOut:").ids, device=DEVICE)
        said = text.embed_tokens(ids)[None].expand(len(x), -1, -1)
        out = text(inputs_embeds=torch.cat([said[:, :1], seen, said[:, 1:]], 1), use_cache=False, output_hidden_states=True).hidden_states[half - 1]
        return quarters(out[:, 1:1 + seen.shape[1]])
    return run


def smolvla(folder):
    """Its picture-and-language part, the way the policy runs it: every token sees every other."""
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
    base = Path(folder).parent / "smolvlm-backbone"
    config = AutoConfig.from_pretrained(base)
    config.text_config.num_hidden_layers = 16
    net = filled(AutoModelForImageTextToText.from_config(config), weights_of(folder, "model.vlm_with_expert.vlm.")).to(HALFWAY).model
    words = AutoTokenizer.from_pretrained(base)

    def run(x, say):
        seen = net.connector(net.vision_model(pixel_values=pixels(x, HALF, 512).to(HALFWAY)).last_hidden_state)
        said = net.text_model.embed_tokens(torch.tensor(words(say + "\n").input_ids, device=DEVICE))[None].expand(len(x), -1, -1)
        both = torch.cat([seen, said], 1) * seen.shape[-1] ** 0.5
        free = torch.zeros(len(x), 1, both.shape[1], both.shape[1], device=DEVICE, dtype=HALFWAY)
        out = net.text_model(inputs_embeds=both, attention_mask=free, use_cache=False, output_hidden_states=True).hidden_states[8]
        return quarters(out[:, :seen.shape[1]])
    return run


def pi05(folder):
    """The PaliGemma part of pi0.5: every token sees every other. Without the robot's state in the sentence."""
    import sentencepiece
    from transformers import GemmaConfig, GemmaModel, SiglipVisionConfig, SiglipVisionModel
    half = 9
    eyes = SiglipVisionModel(SiglipVisionConfig(hidden_size=1152, intermediate_size=4304, num_hidden_layers=27, num_attention_heads=16, patch_size=14, image_size=224, vision_use_head=False))
    filled(eyes, weights_of(folder, "paligemma_with_expert.paligemma.model.vision_tower.")).to(HALFWAY)
    text = GemmaModel(GemmaConfig(vocab_size=8, hidden_size=2048, intermediate_size=16384, num_hidden_layers=half + 1, num_attention_heads=8, num_key_value_heads=1, head_dim=256))
    table = weights_of(folder, "paligemma_with_expert.paligemma.lm_head.")["weight"].to(DEVICE, HALFWAY)
    keep = lambda k: ".layers." not in k or int(k.split(".layers.")[1].split(".")[0]) <= half  # noqa: E731
    w = weights_of(folder, "paligemma_with_expert.paligemma.model.language_model.", None, keep)
    filled(text, w | {"embed_tokens.weight": torch.zeros(8, 2048)}).to(HALFWAY)
    join = {k: v.to(DEVICE, HALFWAY) for k, v in weights_of(folder, "paligemma_with_expert.paligemma.model.multi_modal_projector.linear.").items()}
    words = sentencepiece.SentencePieceProcessor(model_file=str(Path.home() / ".cache/openpi/big_vision/paligemma_tokenizer.model"))

    def run(x, say):
        seen = F.linear(eyes(pixels(x, HALF).to(HALFWAY)).last_hidden_state, join["weight"], join["bias"])  # Gemma scales its input by sqrt(size): so do not divide
        ids = torch.tensor(words.encode(f"Task: {say};\nAction: ", add_bos=True), device=DEVICE)
        said = F.embedding(ids, table)[None].expand(len(x), -1, -1)
        both = torch.cat([seen / 2048 ** 0.5, said], 1)
        free = torch.zeros(len(x), 1, both.shape[1], both.shape[1], device=DEVICE, dtype=HALFWAY)
        out = text(inputs_embeds=both, attention_mask=free, use_cache=False, output_hidden_states=True).hidden_states[half]
        return quarters(out[:, :seen.shape[1]])
    return run


def qwen3vl(folder):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    net = Qwen3VLForConditionalGeneration.from_pretrained(folder, dtype=HALFWAY).to(DEVICE).eval()
    ready, half, got = AutoProcessor.from_pretrained(folder), len(net.model.language_model.layers) // 2, {}
    net.model.language_model.layers = net.model.language_model.layers[:half]

    def run(x, say):
        chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"A robot is asked to: {say}. What has it done so far?"}]}]
        said = ready.apply_chat_template(chat, add_generation_prompt=True)
        given = ready(text=[said] * len(x), images=list(x), return_tensors="pt").to(DEVICE)
        out = net.model(**given, use_cache=False).last_hidden_state
        mine = given["input_ids"] == net.config.image_token_id
        return quarters(out[mine].reshape(len(x), -1, out.shape[-1]))
    return run


def owl(folder):
    from transformers import AutoProcessor, Owlv2ForObjectDetection
    net, ready = Owlv2ForObjectDetection.from_pretrained(folder).to(DEVICE, torch.float16).eval(), AutoProcessor.from_pretrained(folder)
    words = {k: v.to(DEVICE) for k, v in ready.tokenizer(list(THINGS), padding="max_length", max_length=16, return_tensors="pt").items()}
    size = net.config.vision_config.image_size
    scale = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)

    def run(x, say):
        if len(x) > 3:
            return np.concatenate([run(x[i:i + 3], say) for i in range(0, len(x), 3)])
        n = len(x)
        out = net(pixel_values=pixels(x, scale, size).half(), input_ids=words["input_ids"].repeat(n, 1), attention_mask=words["attention_mask"].repeat(n, 1))
        score, best = out.logits.float().sigmoid().max(1)                          # [n, things]
        box = out.pred_boxes.float().gather(1, best[..., None].expand(-1, -1, 4))  # middle, width, height: shares of the picture
        return torch.cat([score[..., None], box], -1).flatten(1).cpu().numpy()
    return run


MODELS = dict(resnet18=resnet18, dinosiglip=dinosiglip, openvla=openvla, smolvla=smolvla, pi05=pi05, qwen3vl=qwen3vl, owl=owl)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="one of " + ", ".join(MODELS) + ", with @shared for the shared camera")
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--weights")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--part", type=int, nargs=2, default=(0, 1), help="only every n-th episode, as: which, n")
    p.add_argument("--below", type=int, default=10 ** 9, help="only episodes with a smaller seed")
    args = p.parse_args()
    name, _, view = args.model.partition("@")
    run, done = None, 0
    for facts in sorted(f for d in args.folders for f in d.rglob("facts.json"))[args.part[0]::args.part[1]]:
        ep = facts.parent
        out, source = ep / f"latent_{args.model}.npy", ep / ("shared.npz" if view else "views.npz")
        if out.exists() or not source.exists() or int(ep.name) >= args.below:
            continue
        run = run or MODELS[name](args.weights)
        x, say = np.load(source)["image" if view else "image_head"], json.loads(facts.read_text())["task"]
        with torch.inference_mode():
            rows = np.concatenate([run(x[i:i + args.batch], say) for i in range(0, len(x), args.batch)])
        assert len(rows) == len(x) and np.isfinite(rows).all(), (ep, rows.shape)
        np.save(out, rows.astype(np.float16 if np.abs(rows).max() < 6e4 else np.float32))
        done += 1
        if done % 20 == 1:
            print(ep, rows.shape, flush=True)
    print("done", done)


if __name__ == "__main__":
    main()
