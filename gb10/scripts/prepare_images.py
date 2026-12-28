#!/usr/bin/env python3
"""Filter image URLs from the Wukong parquet by a configurable pattern, sample,
and download valid product images for the captioning benchmark.

- URL filter: --url-filter regex (default: accept any http(s) URL). The original
  run used a CDN-domain regex to target product-image hosting within the shard;
  substitute your own domain pattern to reproduce that selection behavior.
- Random sample with fixed seed; downloads concurrently until --target valid images
- Validation: PIL-openable, image content-type, short side >= 200px
- Preprocessing per model card: EXIF transpose, alpha composited on white,
  saved as JPEG q88
"""
import argparse
import io
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from PIL import Image, ImageOps

DEFAULT_UA = {"User-Agent": "Mozilla/5.0 (X11; Linux aarch64) vlm-bench/1.0"}


def find_url_column(df):
    """Pick the column whose values look most like http(s) image URLs (dtype-agnostic)."""
    best, best_hits = None, -1
    for c in df.columns:
        try:
            sample = df[c].dropna().astype(str).head(200)
        except Exception:
            continue
        hits = sum(1 for v in sample if v.startswith("http"))
        if hits > best_hits:
            best, best_hits = c, hits
    return best if best_hits > 0 else None


def fetch_one(url, outdir, idx, min_side=200):
    try:
        r = requests.get(url, headers=DEFAULT_UA, timeout=12)
        if r.status_code != 200:
            return None
        ctype = r.headers.get("Content-Type", "")
        if ctype and not ctype.startswith("image/"):
            return None
        img = Image.open(io.BytesIO(r.content))
        img.load()
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, img)
        img = img.convert("RGB")
        w, h = img.size
        if min(w, h) < min_side:
            return None
        path = outdir / f"img_{idx:04d}.jpg"
        img.save(path, "JPEG", quality=88)
        return {"idx": idx, "url": url, "path": str(path), "w": w, "h": h}
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--target", type=int, default=500)
    ap.add_argument("--max-candidates", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--url-filter", default=None,
                    help="regex a URL must match to be a candidate (default: any)")
    a = ap.parse_args()

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"reading {a.parquet} ...", flush=True)
    df = pd.read_parquet(a.parquet)
    print(f"rows={len(df)} columns={list(df.columns)}", flush=True)

    url_col = find_url_column(df)
    if url_col is None:
        print("ERROR: no URL-like column found", file=sys.stderr)
        sys.exit(2)
    print(f"url column: {url_col}", flush=True)

    urls = df[url_col].dropna().astype(str)
    urls = urls[urls.str.match(r"^https?://")]
    if a.url_filter:
        sel = urls[urls.str.contains(re.compile(a.url_filter, re.I))]
    else:
        sel = urls
    print(f"total urls={len(urls)}  matching-filter={len(sel)}", flush=True)
    if len(sel) == 0:
        print("ERROR: no URLs matching --url-filter in this shard", file=sys.stderr)
        sys.exit(3)

    rng = random.Random(a.seed)
    pool = list(dict.fromkeys(sel))  # dedupe, keep order
    rng.shuffle(pool)
    candidates = pool[: a.max_candidates]
    print(f"candidates to try: {len(candidates)} (target {a.target})", flush=True)

    results, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(fetch_one, u, outdir, i): u for i, u in enumerate(candidates)}
        for fut in as_completed(futs):
            r = fut.result()
            if r:
                results.append(r)
            if len(results) >= a.target:
                for f2 in futs:
                    f2.cancel()  # drop queued downloads; in-flight ones finish
                break
    results.sort(key=lambda x: x["idx"])
    # renumber sequentially for cleanliness
    final = []
    for n, r in enumerate(results[: a.target]):
        old = Path(r["path"])
        new = outdir / f"img_{n:04d}.jpg"
        if old != new:
            old.rename(new)
        r["path"] = str(new)
        final.append(r)

    # remove any straggler files not in the final set (in-flight downloads that
    # finished after the break)
    keep = {r["path"] for r in final}
    removed = 0
    for p in outdir.glob("*.jpg"):
        if str(p) not in keep:
            p.unlink()
            removed += 1

    with open(a.manifest, "w") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"DONE: {len(final)} images (removed {removed} strays) in {time.time()-t0:.0f}s -> {a.manifest}", flush=True)


if __name__ == "__main__":
    main()