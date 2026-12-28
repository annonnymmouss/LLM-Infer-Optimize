#!/usr/bin/env python3
"""Cap image pixel area to the official model visual-token budget (1280 tokens).

spatial_factor = patch_size(16) * merge_size(2) = 32 -> sf^2 = 1024 px/token
longest_edge budget = 1280 * 1024 = 1,310,720 pixels (model card recommendation).
Images above the cap are downscaled (LANCZOS) and re-saved JPEG q88; manifest
w/h updated in place.
"""
import json
from pathlib import Path
from PIL import Image

CAP = 1280 * 1024  # 1,310,720 pixels


def main(manifest):
    rows = [json.loads(l) for l in open(manifest)]
    resized = 0
    for r in rows:
        p = Path(r["path"])
        img = Image.open(p)
        w, h = img.size
        if w * h > CAP:
            scale = (CAP / (w * h)) ** 0.5
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            img = img.resize((nw, nh), Image.LANCZOS)
            img.save(p, "JPEG", quality=88)
            r["w"], r["h"] = nw, nh
            resized += 1
    with open(manifest, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"capped {resized}/{len(rows)} images to <={CAP} px area")


if __name__ == "__main__":
    import sys
    main(sys.argv[1])