#!/usr/bin/env python3
"""Transplant an NVFP4-quantized lm_head into the exported untie checkpoint.

modelopt's HF export structurally skips lm_head (top-level module, not in the
layers packing pool) and writes ignore:["lm_head"]. We bypass that:
  1. build a standalone Linear(1024 -> 248320) with the BF16 lm_head weights
  2. quantize it with modelopt NVFP4 (module named 'head' — no disable pattern)
  3. pack it with modelopt's own _export_quantized_weight
  4. verify the packed format by dequantizing (and cross-checking against an
     already-quantized up_proj tensor from the export)
  5. rewrite the checkpoint safetensors: drop BF16 lm_head.weight, add the
     packed lm_head tensors; patch config.json ignore + hf_quant_config
     exclude_modules.
"""
import json
import os
import struct
from pathlib import Path

import torch
import torch.nn as nn

WB = Path(os.environ.get("WB", "/path/to/workbench"))
CKPT_DIR = WB / "models/<model>-NVFP4-untie"
ST_PATH = CKPT_DIR / "model.safetensors"

E2M1_VALS = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)


def header_of(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def dequant_nvfp4(packed_u8, block_scale_f8, global_scale_f32):
    """packed [out, in/2] U8 (2 fp4/byte, low nibble first) -> [out, in] bf16-ish."""
    out, half = packed_u8.shape
    inp = half * 2
    lo = packed_u8 & 0x0F
    hi = (packed_u8 >> 4) & 0x0F
    idx = torch.stack([lo, hi], dim=-1).reshape(out, inp).long()  # low nibble = even idx
    vals = E2M1_VALS.to(packed_u8.device)[idx]
    bs = block_scale_f8.float()  # [out, inp/16]
    bs = bs.repeat_interleave(16, dim=1)[:, :inp]
    return (vals * bs * global_scale_f32.float()).to(torch.bfloat16)


def main():
    from safetensors.torch import load_file, save_file
    import modelopt.torch.quantization as mtq
    from modelopt.torch.export.unified_export_hf import _export_quantized_weight

    hdr = header_of(ST_PATH)
    print("checkpoint tensors:", len(hdr) - 1, flush=True)

    # ---- 1. cross-check format understanding on an existing quantized tensor ----
    sd = load_file(str(ST_PATH))
    up_name = "model.language_model.layers.0.mlp.up_proj"
    orig_bf16 = load_file(str(WB / "models/<model>/model.safetensors"))
    # source BF16 up_proj (tied ckpt has same layer weights)
    src_up = orig_bf16[f"{up_name}.weight"]
    rec_up = dequant_nvfp4(sd[f"{up_name}.weight"], sd[f"{up_name}.weight_scale"],
                           sd[f"{up_name}.weight_scale_2"])
    rel = ((rec_up.float() - src_up.float()).norm() / src_up.float().norm()).item()
    print(f"format cross-check up_proj: relative L2 error = {rel:.4f}", flush=True)
    assert rel < 0.15, "format understanding wrong!"

    # ---- 2. standalone lm_head quantization ----
    lm_bf16 = sd["lm_head.weight"].clone()
    print("lm_head BF16:", tuple(lm_bf16.shape), lm_bf16.dtype, flush=True)

    class HeadModel(nn.Module):
        def __init__(self, lin):
            super().__init__()
            self.head = lin

        def forward(self, x):
            return self.head(x)

    small = HeadModel(nn.Linear(1024, 248320, bias=False).to(torch.bfloat16))
    with torch.no_grad():
        small.head.weight.copy_(lm_bf16)
    small = small.cuda()

    cfg = mtq.NVFP4_DEFAULT_CFG  # 'head' matches no disable pattern
    def calib(m):
        x = torch.randn(2, 64, 1024, device="cuda", dtype=torch.bfloat16) * 8.0
        with torch.no_grad():
            m(x)
    mtq.quantize(small, cfg, forward_loop=calib)
    print("small model quantized; head type:", type(small.head).__name__, flush=True)

    # ---- 3. pack with modelopt's own exporter ----
    _export_quantized_weight(small.head, torch.bfloat16)
    ssd = small.head.state_dict()
    packed = {k: v.cpu() for k, v in ssd.items()}
    print("packed tensors:", {k: (str(v.dtype), tuple(v.shape)) for k, v in packed.items()}, flush=True)

    # ---- 4. verify lm_head roundtrip ----
    rec_lm = dequant_nvfp4(packed["weight"], packed["weight_scale"], packed["weight_scale_2"])
    rel_lm = ((rec_lm.float() - lm_bf16.float()).norm() / lm_bf16.float().norm()).item()
    max_abs = (rec_lm.float() - lm_bf16.float()).abs().max().item()
    print(f"lm_head NVFP4 roundtrip: rel L2 = {rel_lm:.4f}, max abs err = {max_abs:.4f}", flush=True)

    # input_scale convention: mirror the export's placeholder for dynamic quant
    up_is = sd[f"{up_name}.input_scale"]
    print("up_proj.input_scale value:", up_is.item(), flush=True)
    packed["input_scale"] = up_is.clone().cpu()

    # ---- 5. rewrite checkpoint ----
    new_sd = {k: v for k, v in sd.items() if k != "lm_head.weight"}
    new_sd["lm_head.weight"] = packed["weight"]
    new_sd["lm_head.weight_scale"] = packed["weight_scale"]
    new_sd["lm_head.weight_scale_2"] = packed["weight_scale_2"]
    new_sd["lm_head.input_scale"] = packed["input_scale"]
    save_file(new_sd, str(ST_PATH), metadata={"format": "pt"})
    print("checkpoint rewritten:", len(new_sd), "tensors", flush=True)

    # ---- 6. patch configs ----
    cfg_path = CKPT_DIR / "config.json"
    c = json.load(open(cfg_path))
    qc = c.get("quantization_config", {})
    if "lm_head" in qc.get("ignore", []):
        qc["ignore"] = [x for x in qc["ignore"] if x != "lm_head"]
        print("config.json ignore patched:", qc["ignore"], flush=True)
    json.dump(c, open(cfg_path, "w"), indent=2, ensure_ascii=False)

    hq_path = CKPT_DIR / "hf_quant_config.json"
    if hq_path.exists():
        hq = json.load(open(hq_path))
        em = hq.get("quantization", {}).get("exclude_modules")
        if em and "lm_head" in em:
            hq["quantization"]["exclude_modules"] = [x for x in em if x != "lm_head"]
            print("hf_quant_config exclude_modules patched:", hq["quantization"]["exclude_modules"], flush=True)
        json.dump(hq, open(hq_path, "w"), indent=2, ensure_ascii=False)

    print("TRANSPLANT_DONE", flush=True)


if __name__ == "__main__":
    main()