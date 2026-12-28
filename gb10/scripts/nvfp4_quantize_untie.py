#!/usr/bin/env python3
"""NVFP4 re-quantization with UNTIED lm_head (so lm_head gets quantized too).

Rationale: profiling showed the tied BF16 lm_head (248320x1024, 508MB) runs a
sm_80 WMMA cuBLASLt fallback at ~2.2-4.4ms per decode step = ~79% of GPU kernel
time. Quantizing lm_head to NVFP4 cuts weight traffic 4x (508MB -> 127MB).

Steps: load BF16 model with tie_word_embeddings=False, copy embed->lm_head,
quantize with NVFP4_DEFAULT_CFG (lm_head now a regular Linear), export.
"""
import argparse
import random
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

PROMPT = ("请观察这张商品图,用一句简洁的中文描述商品主体及其关键可见属性"
          "(如品类、颜色、材质、款式),不要编造图中没有的信息。")


def load_image(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, image).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-calib", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import modelopt
    import modelopt.torch.quantization as mtq
    print("modelopt:", getattr(modelopt, "__version__", "?"), flush=True)

    processor = AutoProcessor.from_pretrained(args.src)
    model = AutoModelForImageTextToText.from_pretrained(
        args.src, torch_dtype=torch.bfloat16, tie_word_embeddings=False,
    ).to("cuda").eval()

    # untie: give lm_head its own copy of the embedding weights
    model.config.tie_word_embeddings = False
    embed = model.get_input_embeddings().weight
    with torch.no_grad():
        model.lm_head.weight.copy_(embed)
    print("lm_head untied:", model.lm_head.weight.data_ptr() != embed.data_ptr(),
          "| shape:", tuple(model.lm_head.weight.shape), flush=True)

    paths = sorted(Path(args.images_dir).glob("*.jpg"))
    random.Random(args.seed).shuffle(paths)
    paths = paths[: args.num_calib]

    def calib_forward(model):
        model.eval()
        with torch.no_grad():
            for i, p in enumerate(paths):
                messages = [{"role": "user", "content": [
                    {"type": "image", "image": load_image(p)},
                    {"type": "text", "text": PROMPT},
                ]}]
                inputs = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    enable_thinking=False, return_dict=True, return_tensors="pt",
                ).to("cuda")
                model(**inputs)
                if (i + 1) % 32 == 0:
                    print(f"  calib {i+1}/{len(paths)}", flush=True)

    # NVFP4_DEFAULT_CFG ships '*lm_head*: {enable: False}'. Per modelopt docs the
    # entry sets quantizer attributes for lm_head — give it the FULL NVFP4
    # quantizer config (mirroring *weight_quantizer) to enable quantization.
    import copy
    cfg = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
    qc = cfg.setdefault("quant_cfg", {})
    wq = copy.deepcopy(qc.get("*weight_quantizer", {}))
    wq["enable"] = True
    for k in list(qc.keys()):
        if "lm_head" in k:
            qc[k] = wq
            print(f"quant_cfg[{k}] = full NVFP4 config: {wq}", flush=True)

    t0 = time.time()
    mtq.quantize(model, cfg, forward_loop=calib_forward)
    print(f"quantize done in {time.time()-t0:.0f}s", flush=True)

    # debug: inspect lm_head quantizer state
    lm = model.lm_head
    print("lm_head type:", type(lm).__name__, flush=True)
    for attr in ("weight_quantizer", "input_quantizer"):
        q = getattr(lm, attr, None)
        if q is None:
            print(f"  {attr}: MISSING", flush=True)
        else:
            en = getattr(q, "enable", None)
            if en is None and hasattr(q, "enabled"):
                en = q.enabled
            print(f"  {attr}: present, enable={en}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from modelopt.torch.export import export_hf_checkpoint
    export_hf_checkpoint(model, dtype=torch.bfloat16, export_dir=str(out))
    print("exported", flush=True)
    processor.save_pretrained(str(out))

    # verify: lm_head present + quantized config covers it
    import json
    cfg = json.load(open(out / "config.json"))
    qc = cfg.get("quantization_config", {})
    print("tie_word_embeddings:", cfg.get("tie_word_embeddings"), flush=True)
    print("ignore:", str(qc.get("ignore"))[:200], flush=True)
    from safetensors import safe_open
    f = safe_open(str(out / "model.safetensors"), "pt")
    lm = [k for k in f.keys() if "lm_head" in k]
    print("lm_head tensors:", lm[:6], flush=True)
    for k in lm[:3]:
        s = f.get_slice(k)
        print(" ", k, s.get_dtype(), s.get_shape(), flush=True)
    print("NVFP4_UNTIE_DONE ->", out, flush=True)


if __name__ == "__main__":
    main()