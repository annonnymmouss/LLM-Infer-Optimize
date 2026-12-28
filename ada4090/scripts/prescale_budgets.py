"""Prescale images to arbitrary vis-token budgets — EXACT copy of prescale_images384.py
smart_resize logic, with MAX_PX parameterized. Usage: prescale_budgets.py <budget> [...]
"""
import sys, math, os
from pathlib import Path
import cv2

WB = Path(os.environ.get("WB", "/path/to/workbench"))
SRC = WB / "data" / "images"
FACTOR = 32
MIN_PX = 65536

def smart_resize(height, width, MAX_PX):
    """Qwen2-VL smart_resize with factor/min/max (identical to prescale_images384.py)."""
    h_bar = max(FACTOR, round(height / FACTOR) * FACTOR)
    w_bar = max(FACTOR, round(width / FACTOR) * FACTOR)
    if h_bar * w_bar > MAX_PX:
        beta = math.sqrt((height * width) / MAX_PX)
        h_bar = math.floor(height / beta / FACTOR) * FACTOR
        w_bar = math.floor(width / beta / FACTOR) * FACTOR
    elif h_bar * w_bar < MIN_PX:
        beta = math.sqrt(MIN_PX / (height * width))
        h_bar = math.ceil(height * beta / FACTOR) * FACTOR
        w_bar = math.ceil(width * beta / FACTOR) * FACTOR
    return h_bar, w_bar

for budget in sys.argv[1:]:
    b = int(budget)
    max_px = b * 1024
    dst = WB / "data" / f"images{b}"
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(SRC.glob("*.jpg"))
    toks = []
    for f in files:
        im = cv2.imread(str(f))
        h, w = im.shape[:2]
        hb, wb = smart_resize(h, w, max_px)
        out = cv2.resize(im, (wb, hb), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(dst / f.name), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        toks.append(hb * wb // 1024)
    import statistics
    print(f"budget {b}: {len(files)} images -> {dst.name}/  "
          f"tokens med={int(statistics.median(toks))} min={min(toks)} max={max(toks)}")
