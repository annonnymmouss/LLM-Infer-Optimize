#!/usr/bin/env python3
"""Offline correctness test for the VLLM_LMHEAD_FP8 patch path.

Compares _fp8_head_apply vs BF16 F.linear on realistic distributions:
  weight ~ N(0, 0.02) (embedding-like), hidden ~ post-RMSNorm O(1).
Reports relative L2 error + argmax agreement (what sampling actually cares about).
"""
import os, sys
sys.path.insert(0, os.path.join(os.environ.get("WB", "/path/to/workbench"),
                                "venv/lib/python3.12/site-packages"))

import torch
from vllm.model_executor.layers.logits_processor import _fp8_head_apply


class FakeLMHead:
    def __init__(self, w):
        self.weight = w


def main():
    torch.manual_seed(0)
    dev = "cuda"
    N, K = 248320, 1024
    w = (torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02)
    w.data = w  # FakeLMHead.weight is a plain tensor here; .data access works
    head = FakeLMHead(w)

    for M in [1, 16, 600]:
        # post-RMSNorm-like hidden: unit-ish scale with outliers
        h = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
        h = h / h.norm(dim=1, keepdim=True).mean() * 2.0
        ref = h.float() @ w.float().t()  # fp32 reference
        ref_bf16 = torch.nn.functional.linear(h, w)
        out = _fp8_head_apply(head, h, None)
        assert out is not None, "FP8 path returned None (failed)!"
        rel_l2 = ((out.float() - ref_bf16.float()).norm() / ref_bf16.float().norm()).item()
        # argmax agreement (top-1 token identity)
        am_ref = ref_bf16.argmax(dim=-1)
        am_fp8 = out.argmax(dim=-1)
        agree = (am_ref == am_fp8).float().mean().item()
        # top-5 overlap
        t5_ref = ref_bf16.topk(5, dim=-1).indices
        t5_fp8 = out.topk(5, dim=-1).indices
        t5_ov = [len(set(a.tolist()) & set(b.tolist())) / 5 for a, b in zip(t5_ref, t5_fp8)]
        print(f"M={M:4d}: rel_L2={rel_l2:.4f} argmax_agree={agree:.2f} top5_overlap={sum(t5_ov)/len(t5_ov):.2f}")

    # timing check through the patched path
    import time
    h = torch.randn(1, K, dtype=torch.bfloat16, device=dev)
    for _ in range(10):
        _fp8_head_apply(head, h, None)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50):
        _fp8_head_apply(head, h, None)
    torch.cuda.synchronize()
    print(f"patched FP8 path M=1: {(time.time()-t0)/50*1000:.2f} ms (microbench raw _scaled_mm was 0.27ms)")


if __name__ == "__main__":
    main()