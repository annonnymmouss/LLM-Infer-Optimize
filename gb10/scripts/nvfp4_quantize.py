#!/usr/bin/env python3
"""Quantize <model> BF16 -> NVFP4 with NVIDIA ModelOpt.

Runs inside the nvcr.io/nvidia/pytorch container (torch preinstalled) with
`pip install nvidia-modelopt`. Calibration uses our product images + the
caption prompt (no labels needed; activation-stat collection only).

Usage:
  python nvfp4_quantize.py --src $WB/models/<model> \
      --images-dir $WB/data/images --out $WB/models/<model>-NVFP4 \
      --num-calib 128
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
    print("modelopt version:", getattr(modelopt, "__version__", "?"), flush=True)
    fp4_cfgs = [c for c in dir(mtq) if "FP4" in c.upper() and "CFG" in c.upper()]
    print("FP4 configs available:", fp4_cfgs, flush=True)
    cfg_name = next((c for c in ["NVFP4_DEFAULT_CFG", "FP4_DEFAULT_CFG"] if c in fp4_cfgs), None)
    if cfg_name is None:
        raise SystemExit("no FP4/NVFP4 config found in modelopt")
    cfg = getattr(mtq, cfg_name)
    print("using config:", cfg_name, flush=True)

    processor = AutoProcessor.from_pretrained(args.src)
    model = AutoModelForImageTextToText.from_pretrained(
        args.src, torch_dtype=torch.bfloat16,
    ).to("cuda").eval()

    paths = sorted(Path(args.images_dir).glob("*.jpg"))
    random.Random(args.seed).shuffle(paths)
    paths = paths[: args.num_calib]
    print(f"calibration samples: {len(paths)}", flush=True)

    def calib_forward(model):
        model.eval()
        n = 0
        with torch.no_grad():
            for p in paths:
                messages = [{"role": "user", "content": [
                    {"type": "image", "image": load_image(p)},
                    {"type": "text", "text": PROMPT},
                ]}]
                inputs = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    enable_thinking=False, return_dict=True, return_tensors="pt",
                ).to("cuda")
                model(**inputs)
                n += 1
                if n % 32 == 0:
                    print(f"  calib {n}/{len(paths)}", flush=True)

    t0 = time.time()
    mtq.quantize(model, cfg, forward_loop=calib_forward)
    print(f"quantize done in {time.time()-t0:.0f}s", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from modelopt.torch.export import export_hf_checkpoint
    try:
        # modelopt >= 0.3x API: (model, dtype, export_dir, save_modelopt_state)
        export_hf_checkpoint(model, dtype=torch.bfloat16, export_dir=str(out))
        print("exported via new API export_hf_checkpoint(model, dtype, export_dir)", flush=True)
    except TypeError as e:
        print("new API failed:", repr(e), "-> legacy API", flush=True)
        export_hf_checkpoint(model, processor.tokenizer, str(out), mode="hf")
    processor.save_pretrained(str(out))
    print("NVFP4_QUANTIZE_DONE ->", out, flush=True)


if __name__ == "__main__":
    main()