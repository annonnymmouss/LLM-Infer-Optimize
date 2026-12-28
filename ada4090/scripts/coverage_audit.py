#!/usr/bin/env python3
"""lm_head vocab-prune coverage audit.

Method (see ../OPTIMIZATION.md §3.2): generate captions with the UNPRUNED
(full-vocab) head under the same protocol, re-tokenize the outputs, and measure
what fraction of token positions / captions want tokens OUTSIDE the prune set.
This directly measures whether the prune set covers "what the model wants to
write" — more fundamental than comparing output texts (which is noise-limited
at temp 0.7; see ../METHODOLOGY.md §2).

Usage:
  python coverage_audit.py --tokenizer <model_dir> \
      --prune-vocab <vocab.json> \
      --unpruned-texts <bench_output_unpruned.json> \
      [--control-texts <bench_output_pruned.json>] \
      [--growth] [--top 15]

Inputs: bench_client.py --save-texts outputs (records[].text).
prune-vocab: {"ids": [...]} (the VLLM_LMHEAD_PRUNE file).

Outputs:
  - out-of-set rates: unique ids / token positions / captions (vs prune set)
  - top out-of-set tokens by frequency
  - optional type-token growth curve + power-law fit. WARNING: the fit
    degenerates (b > 1) while the curve is unsaturated — extrapolation is
    order-of-magnitude guidance only, never a planning number.
"""
import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer


def load_texts(fp):
    return [r["text"] for r in json.load(open(fp))["records"]
            if r.get("ok") and r.get("text")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="model dir (HF tokenizer)")
    ap.add_argument("--prune-vocab", required=True)
    ap.add_argument("--unpruned-texts", required=True,
                    help="bench_client.py --save-texts output from the UNPRUNED head")
    ap.add_argument("--control-texts", default=None,
                    help="optional: pruned-head output for cross-check")
    ap.add_argument("--growth", action="store_true",
                    help="also print type-token growth curve + power-law fit")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    prune = set(json.load(open(args.prune_vocab))["ids"])

    unp = load_texts(args.unpruned_texts)
    print(f"captions (unpruned run): {len(unp)}")
    if args.control_texts:
        pru = load_texts(args.control_texts)
        P = [tok.encode(t, add_special_tokens=False) for t in pru]
        p_all = {i for ids in P for i in ids}
        print(f"captions (pruned control run): {len(pru)}  unique ids: {len(p_all)}")

    U = [tok.encode(t, add_special_tokens=False) for t in unp]
    u_all = {i for ids in U for i in ids}
    oos_ids = {i for i in u_all if i not in prune}
    oos_pos = sum(1 for ids in U for i in ids if i not in prune)
    tot_pos = sum(len(ids) for ids in U)
    cap_oos = sum(1 for ids in U if any(i not in prune for i in ids))

    print("\n=== coverage verdict ===")
    print(f"unique ids: unpruned={len(u_all)}  prune-set={len(prune)}")
    print(f"OUT-OF-SET unique ids: {len(oos_ids)} "
          f"({100 * len(oos_ids) / max(len(u_all), 1):.2f}%)")
    print(f"OUT-OF-SET token positions: {oos_pos}/{tot_pos} "
          f"({100 * oos_pos / max(tot_pos, 1):.4f}%)")
    print(f"captions with >=1 out-of-set token: {cap_oos}/{len(U)} "
          f"({100 * cap_oos / len(U):.1f}%)")
    c = Counter(i for ids in U for i in ids if i not in prune)
    print(f"top {args.top} out-of-set tokens:",
          [(tok.decode([i]), n) for i, n in c.most_common(args.top)])

    if args.growth:
        print("\n=== type-token growth (cumulative) ===")
        cum, seen = [], set()
        for ids in U:
            seen.update(ids)
            cum.append(len(seen))
        for n in [50, 100, 200, 300, 400, 500]:
            if n <= len(cum):
                print(f"  n={n:4d}: unique={cum[n - 1]}")
        xs = [math.log(n) for n in range(20, len(cum) + 1, 20)]
        ys = [math.log(cum[n - 20]) for n in range(20, len(cum) + 1, 20)]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        b = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
             / sum((x - mx) ** 2 for x in xs))
        a = my - b * mx
        print(f"power-law fit: unique(n) ~ {math.exp(a):.2f} * n^{b:.3f}")
        for tgt in [1500, 5000, 10000, 50000]:
            print(f"  extrapolated unique @ {tgt} captions: "
                  f"{math.exp(a) * tgt ** b:,.0f}")
        print("NOTE: unsaturated curves give b > 1 — extrapolation is "
              "order-of-magnitude guidance only.")


if __name__ == "__main__":
    main()