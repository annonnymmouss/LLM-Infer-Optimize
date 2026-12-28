#!/usr/bin/env python
"""500-img embedding quality eval (full set; method in ../METHODOLOGY.md §4)."""
import sys, os, json, statistics
from pathlib import Path

WB = Path(os.environ.get("WB", "/path/to/workbench"))
MODEL = WB / "models" / "Qwen3-VL-Embedding-2B"
sys.path.insert(0, str(MODEL / "scripts"))

import torch
from qwen3_vl_embedding import Qwen3VLEmbedder

CONFIGS = {
    "native800": WB / "results/quality500/native800.json",
    "b384ref":   WB / "results/quality500/b384.json",
    "b256":      WB / "results/quality500/b256.json",
    "b144":      WB / "results/quality500/b144.json",
    "b128":      WB / "results/quality500/b128.json",
}
N = 500

def load_texts(fp):
    recs = [r for r in json.load(open(fp))["records"] if r.get("ok") and r.get("text")]
    return [r["text"] for r in recs[:N]]

def main():
    texts = {}
    for k, v in CONFIGS.items():
        if v.exists():
            texts[k] = load_texts(v)
            print(f"{k}: {len(texts[k])} texts")
        else:
            print(f"MISSING {k}: {v}")
    n = min(len(v) for v in texts.values())
    print(f"paired images: {n}")

    imgs = sorted((WB / "data/images").glob("*.jpg"))[:n]
    assert len(imgs) == n

    print("loading embedder...")
    emb = Qwen3VLEmbedder(str(MODEL), torch_dtype=torch.bfloat16)

    def embed_batch(items, bs=8):
        out = []
        for i in range(0, len(items), bs):
            out.append(emb.process(items[i:i+bs], normalize=True).cpu())
            if (i // bs) % 10 == 0:
                print(f"  embedded {min(i+bs, len(items))}/{len(items)}", flush=True)
        return torch.cat(out)

    print("embedding images (800px originals)...")
    E_img = embed_batch([{"image": str(p)} for p in imgs], bs=6)

    E_txt = {}
    for k, ts in texts.items():
        print(f"embedding texts {k}...")
        E_txt[k] = embed_batch([{"text": t} for t in ts[:n]], bs=32)

    def cos(A, B):
        return (A * B).sum(-1)

    results = {"n": n, "model": "Qwen3-VL-Embedding-2B"}
    print("\n===== image-text similarity (cos(img@800, caption)) =====")
    for k in texts:
        s = cos(E_img, E_txt[k][:n])
        sl = sorted(s.tolist())
        results[f"imgtxt_{k}"] = {"mean": round(s.mean().item(), 4),
                                   "p10": round(sl[n//10], 4), "min": round(sl[0], 4)}
        print(f"  {k:10s} mean={results[f'imgtxt_{k}']['mean']:.4f} "
              f"p10={results[f'imgtxt_{k}']['p10']:.4f} min={results[f'imgtxt_{k}']['min']:.4f}")

    print("\n===== text-text similarity vs b384ref =====")
    if "b384ref" in E_txt:
        for k in texts:
            if k == "b384ref":
                continue
            s = cos(E_txt["b384ref"][:n], E_txt[k][:n])
            sl = sorted(s.tolist())
            results[f"texttxt_vs384_{k}"] = {"mean": round(s.mean().item(), 4),
                                              "p10": round(sl[n//10], 4)}
            print(f"  {k:10s} mean={results[f'texttxt_vs384_{k}']['mean']:.4f} "
                  f"p10={results[f'texttxt_vs384_{k}']['p10']:.4f}")

    s_cross = (E_img[:250] @ E_img[250:500].T) if n == 500 else (E_img[:n//2] @ E_img[n//2:].T)
    print(f"\nsanity cross-image cos: mean={s_cross.mean().item():.4f} max={s_cross.max().item():.4f}")

    out = WB / "results/embedding_quality_eval_500.json"
    json.dump(results, open(out, "w"), indent=2, ensure_ascii=False)
    print(f"saved: {out}")

if __name__ == "__main__":
    main()
