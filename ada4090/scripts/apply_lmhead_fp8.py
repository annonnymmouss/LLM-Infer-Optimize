#!/usr/bin/env python3
"""Deterministic applier for the runtime FP8 lm_head + vocab-prune patch
(combo-final component; see ../OPTIMIZATION.md §3).

Usage:
  python apply_lmhead_fp8.py <venv_prefix>          # apply (idempotent)
  python apply_lmhead_fp8.py <venv_prefix> --revert # revert

Targets vllm 0.36.0 `model_executor/layers/logits_processor.py`. Three hunks:

  A. imports: add `json`, `os`
  B. helper block after `logger = init_logger(__name__)`:
     `_fp8_head_apply()` — quantizes the lm_head weight ONCE into a cached GPU
     FP8 e4m3 copy (tied embedding weight is never mutated; per-vocab-token
     weight scaling + per-token dynamic activation scaling, RowWise
     `torch._scaled_mm`). Optional vocab pruning via VLLM_LMHEAD_PRUNE=
     /path/to/{"ids":[...]}: index_select the kept rows before quantizing,
     then scatter logits back into a full-vocab zero tensor (downstream
     sampler/detokenizer unchanged; out-of-set tokens get zero logits ->
     sampler falls back to best in-set token). Any failure permanently
     disables the path and falls back to BF16.
  C. `_apply_head()` entry: env-gated branch (VLLM_LMHEAD_FP8=1) calling the
     helper when the head is unquantized and head_dtype matches.

Runtime env (see ../REPRODUCE.md §3):
  VLLM_LMHEAD_FP8=1                      enable the FP8 path
  VLLM_LMHEAD_PRUNE=<vocab.json>         optional prune ({"ids":[...]})

Verification after apply: `grep -c VLLM_LMHEAD_FP8 <file>` >= 3, then serve
with VLLM_LMHEAD_FP8=1 and watch for the startup log line
"VLLM_LMHEAD_FP8: lm_head quantized to FP8 e4m3 rowwise".
"""
import sys
import os

MARK = "VLLM_LMHEAD_FP8"

# ---- Hunk A: imports -------------------------------------------------------
OLD_A = """from collections.abc import Callable
from functools import cache

import torch"""
NEW_A = """from collections.abc import Callable
from functools import cache
import json
import os

import torch"""

# ---- Hunk B: helper block ---------------------------------------------------
OLD_B = """logger = init_logger(__name__)


@cache
def _flashinfer_topk()"""

BLOCK_B = '''# ---- RTX 4090 campaign: runtime FP8 lm_head (env-gated, default OFF) ----
# VLLM_LMHEAD_FP8=1: replace the BF16 lm_head GEMM with FP8 e4m3 _scaled_mm.
# Weight is quantized ONCE into a cached GPU copy (tied embed_tokens weight is
# NEVER mutated); activations use per-tensor dynamic scaling. Any failure falls
# back to the BF16 path permanently.
# Microbenchmark (sm_89 4090, N=248320 K=1024, measured BW 940GB/s):
#   FP8 0.27ms vs BF16 0.50ms @ M=1 (1.85x); 0.28 vs 0.55 @ M=16 (1.96x) — both at mem floors.
_FP8_HEAD_CACHE: dict = {}
_FP8_HEAD_DISABLED = False


def _fp8_head_apply(lm_head, hidden_states, embedding_bias):
    """FP8 logits via _scaled_mm; returns None (and disables) on any failure.

    Optional vocab pruning: VLLM_LMHEAD_PRUNE=/path/to/{"ids":[...]} slices the
    lm_head weight rows to the safe-vocab subset before quantizing (GEMM reads
    |S|xK instead of N xK), then scatters logits back into a full-vocab zero
    tensor so all downstream vllm internals (sampler, detokenizer) stay unchanged.
    Out-of-set tokens get zero logits -> sampler falls back to best in-set token
    (graceful paraphrase, never a crash).
    """
    global _FP8_HEAD_DISABLED
    if _FP8_HEAD_DISABLED:
        return None
    try:
        key = id(lm_head)
        cached = _FP8_HEAD_CACHE.get(key)
        if cached is None:
            w_full = lm_head.weight.data  # [N, K] BF16 (tied with embed_tokens — read-only!)
            n_orig_mb = w_full.numel() * 2 / 1e6
            prune_path = os.environ.get("VLLM_LMHEAD_PRUNE")
            idx = None
            if prune_path:
                with open(prune_path) as f:
                    ids = sorted(set(int(i) for i in json.load(f)["ids"]))
                idx = torch.tensor(ids, dtype=torch.long, device=w_full.device)
                w_full = w_full.index_select(0, idx)  # [|S|, K]
            # per-vocab-token (per-output-channel) weight scaling: scale_b (1,N)
            # in RowWise _scaled_mm = per-column of mat2 [K,N] = per-row of W.
            scale_b_row = (w_full.abs().amax(dim=1).float() / 448.0).clamp(min=1e-12).reshape(1, -1)
            w8 = (w_full.float() / scale_b_row.t()).to(torch.float8_e4m3fn)
            scale_b_row = scale_b_row.contiguous()
            cached = (w8.t(), scale_b_row, idx)  # mat2 must be [K, N'] col-major view
            _FP8_HEAD_CACHE[key] = cached
            logger.info("VLLM_LMHEAD_FP8: lm_head quantized to FP8 e4m3 rowwise "
                        "(per-vocab scale_b mean=%.6g, %.0fMB -> %.0fMB%s)",
                        scale_b_row.mean().item(), n_orig_mb, w8.numel() / 1e6,
                        f", pruned vocab {len(ids)}" if idx is not None else "")
        w8t, scale_b_row, idx = cached
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        # per-row (per-token) dynamic activation scaling — better precision than
        # per-tensor at batch M; _scaled_mm RowWise: scale_a (M,1), scale_b (1,N)
        x_amax = flat.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-12)  # [M,1]
        scale_a = x_amax / 448.0
        x8 = (flat.float() / scale_a).to(torch.float8_e4m3fn)
        logits = torch._scaled_mm(x8, w8t, scale_a=scale_a.contiguous(),
                                  scale_b=scale_b_row, out_dtype=hidden_states.dtype)
        if idx is not None:
            n_full = lm_head.weight.shape[0]
            logits_full = torch.zeros(*logits.shape[:-1], n_full,
                                      dtype=logits.dtype, device=logits.device)
            logits_full.index_copy_(-1, idx, logits)
            logits = logits_full
        if embedding_bias is not None:
            logits = logits + embedding_bias.to(logits.dtype)
        return logits.reshape(*hidden_states.shape[:-1], -1)
    except Exception as e:
        logger.warning("VLLM_LMHEAD_FP8 path failed (%r); disabling, falling back to BF16", e)
        _FP8_HEAD_DISABLED = True
        return None'''

NEW_B = "logger = init_logger(__name__)\n\n" + BLOCK_B + "\n\n\n@cache\ndef _flashinfer_topk()"

# ---- Hunk C: _apply_head entry ----------------------------------------------
OLD_C = '''        """Project hidden states through the lm_head, honoring head_dtype."""
        if self.head_dtype is None or self.head_dtype == hidden_states.dtype:
            return lm_head.quant_method.apply('''
NEW_C = '''        """Project hidden states through the lm_head, honoring head_dtype."""
        # NOTE: head_dtype is a ModelConfig property that resolves to the model
        # dtype for generation models (never None) — match the BF16-path entry
        # condition instead of checking for None.
        if (os.environ.get("VLLM_LMHEAD_FP8") == "1"
                and (self.head_dtype is None or self.head_dtype == hidden_states.dtype)
                and isinstance(lm_head.quant_method,
                               (UnquantizedEmbeddingMethod, UnquantizedLinearMethod))):
            out = _fp8_head_apply(lm_head, hidden_states, embedding_bias)
            if out is not None:
                return out
        if self.head_dtype is None or self.head_dtype == hidden_states.dtype:
            return lm_head.quant_method.apply('''

HUNKS = [("A", OLD_A, NEW_A), ("B", OLD_B, NEW_B), ("C", OLD_C, NEW_C)]


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    venv = sys.argv[1]
    revert = "--revert" in sys.argv
    path = os.path.join(venv, "lib", "python3.12", "site-packages", "vllm",
                        "model_executor", "layers", "logits_processor.py")
    if not os.path.exists(path):
        sys.exit(f"NOT FOUND: {path} (check venv prefix / python version dir)")
    src = open(path).read()

    if revert:
        if MARK not in src:
            print("NOT_APPLIED (nothing to revert)")
            return
        for name, old, new in HUNKS:
            if new not in src:
                sys.exit(f"REVERT HUNK {name}: patched text not found — "
                         "file may have been edited; restore from vllm reinstall")
            src = src.replace(new, old)
        open(path, "w").write(src)
        print("REVERTED", path)
        return

    if MARK in src:
        print("ALREADY_APPLIED", path)
        return
    for name, old, new in HUNKS:
        if old not in src:
            sys.exit(f"ANCHOR HUNK {name} NOT FOUND in {path} — "
                     "vllm version mismatch? (anchors are for 0.36.0)")
        src = src.replace(old, new)
    open(path, "w").write(src)
    print("APPLIED", path)


if __name__ == "__main__":
    main()