#!/usr/bin/env python3
"""Compare caption quality across engine/quant configs on a fixed image subset.

Inputs: results/quality/<config>.json  (bench_client outputs with --save-texts)
Reference: the BF16 vLLM config (or --reference).

Metrics per config vs reference:
  - length stats (chars, completion tokens)
  - char-bigram overlap with reference caption (0-1, loose semantic proxy)
  - empty/failed rate
Also dumps a side-by-side sample for manual review.
"""
import argparse
import json
import re
import statistics
from pathlib import Path


def bigrams(s):
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) > 1 else {s} if s else set()


def overlap(a, b):
    ba, bb = bigrams(a), bigrams(b)
    if not ba or not bb:
        return 0.0
    return len(ba & bb) / len(ba | bb)


def load(path):
    d = json.load(open(path))
    recs = [r for r in d.get("records", []) if r.get("ok") and r.get("text")]
    by_path = {}
    for r in recs:
        key = Path(r.get("path", "")).name if r.get("path") else None
        by_path[key] = r
    return d, recs, by_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality-dir", required=True)
    ap.add_argument("--reference", default="vllm-bf16")
    ap.add_argument("--sample", type=int, default=8)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    qdir = Path(a.quality_dir)
    files = sorted(qdir.glob("*.json"))
    configs = {}
    for f in files:
        name = f.stem
        d, recs, by_path = load(f)
        configs[name] = {"file": f, "data": d, "recs": recs, "by_path": by_path}

    if a.reference not in configs:
        print(f"WARNING: reference '{a.reference}' not found; using first config")
        a.reference = files[0].stem if files else None
    ref = configs.get(a.reference)
    if ref is None:
        raise SystemExit("no quality files found")

    # index reference by image order (bench records have no path unless we add; use order)
    ref_recs = ref["recs"]
    rows = []
    for name, c in configs.items():
        recs = c["recs"]
        lens = [len(r["text"]) for r in recs]
        toks = [r.get("completion_tokens") or 0 for r in recs]
        # align by index (same image order across configs)
        ov = []
        n = min(len(recs), len(ref_recs))
        for i in range(n):
            ov.append(overlap(recs[i]["text"], ref_recs[i]["text"]))
        rows.append({
            "config": name,
            "n": len(recs),
            "chars_mean": round(statistics.mean(lens), 1) if lens else None,
            "chars_p50": statistics.median(lens) if lens else None,
            "tokens_mean": round(statistics.mean(toks), 1) if toks else None,
            "bigram_overlap_vs_ref": round(statistics.mean(ov), 3) if ov else None,
            "fail_rate": round(1 - len(recs) / max(1, c["data"].get("config", {}).get("n_records", len(recs))), 3),
        })

    print(json.dumps(rows, ensure_ascii=False, indent=1))
    with open(a.output, "w") as f:
        json.dump({"rows": rows, "reference": a.reference}, f, ensure_ascii=False, indent=1)

    # side-by-side sample
    print("\n=== sample captions (first %d images) ===" % a.sample)
    sample_idx = list(range(min(a.sample, len(ref_recs))))
    for i in sample_idx:
        print(f"\n--- image #{i} ---")
        for name in configs:
            recs = configs[name]["recs"]
            t = recs[i]["text"] if i < len(recs) else "<missing>"
            print(f"[{name}] {t}")


if __name__ == "__main__":
    main()