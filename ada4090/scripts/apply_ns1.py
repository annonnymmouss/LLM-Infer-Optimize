#!/usr/bin/env python3
"""Deterministic applier for the FA2 num_splits=1 patch (combo-final-v2 component).

Usage:
  python apply_ns1.py <venv_prefix>          # apply (idempotent)
  python apply_ns1.py <venv_prefix> --revert # revert

Patches vllm/vllm_flash_attn/flash_attn_interface.py: in the fa_version==2
branch of flash_attn_varlen_func, the num_splits argument passed to
_vllm_fa2_C.varlen_fwd is forced to 1 (disables split-KV + combine kernels).
"""
import sys, os

MARK = "VLLM_NS1_PATCH"
OLD = """            return_softmax_lse and dropout_p > 0,
            num_splits,
            None,
        )
    elif fa_version == 3:"""
NEW = """            return_softmax_lse and dropout_p > 0,
            1,  # VLLM_NS1_PATCH: force num_splits=1 (no split-KV) A/B experiment
            None,
        )
    elif fa_version == 3:"""

def main():
    venv = sys.argv[1]
    revert = "--revert" in sys.argv
    path = os.path.join(venv, "lib", "python3.12", "site-packages", "vllm",
                        "vllm_flash_attn", "flash_attn_interface.py")
    src = open(path).read()
    if revert:
        if MARK in src:
            open(path, "w").write(src.replace(NEW, OLD))
            print("REVERTED", path)
        else:
            print("NOT_APPLIED (nothing to revert)")
        return
    if MARK in src:
        print("ALREADY_APPLIED", path)
        return
    if OLD not in src:
        sys.exit(f"ANCHOR NOT FOUND in {path} — vllm version mismatch?")
    open(path, "w").write(src.replace(OLD, NEW))
    print("APPLIED", path)

if __name__ == "__main__":
    main()
