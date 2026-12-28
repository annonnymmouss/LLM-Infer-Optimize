#!/usr/bin/env python
"""Build lm_head prune vocab v3 = v2(observed union) ∪ COV-out-of-set ∪ Wukong domain text vocab.
Hypothesis tested: a public domain text corpus covers the caption model's
out-of-set token demands (see ../OPTIMIZATION.md §3.2).
"""
import json, os, sys, time
from pathlib import Path
from collections import Counter

WB = Path(os.environ.get("WB", "/path/to/workbench"))
sys.path.insert(0, str(WB / "venv/lib/python3.12/site-packages"))
from transformers import AutoTokenizer

PARQUET = Path(os.environ.get("WUKONG_PARQUET",
                              str(WB / "data/wukong_train0.parquet")))
OUT = WB / "results/lmhead_prune_vocab_v3.json"

t0 = time.time()
tok = AutoTokenizer.from_pretrained(str(WB / "models/<model>"))
v2 = set(json.load(open(WB / "results/lmhead_prune_vocab_v2.json"))["ids"])
print(f"v2 set: {len(v2)} ids")

# --- COV out-of-set ids (the unpruned 500-img run) ---
recs = [r["text"] for r in json.load(open(WB / "results/exp_cov_unpruned.json"))["records"] if r.get("ok") and r.get("text")]
cov_ids = set()
for t in recs:
    cov_ids.update(tok.encode(t, add_special_tokens=False))
cov_oos = {i for i in cov_ids if i not in v2}
print(f"COV run: {len(recs)} captions, {len(cov_ids)} unique ids, {len(cov_oos)} out-of-v2")

# --- Wukong text vocab ---
import pyarrow.parquet as pq
pf = pq.ParquetFile(PARQUET)
print(f"parquet schema: {pf.schema_arrow.names}, rows: {pf.metadata.num_rows}")
# find caption-like column
cols = pf.schema_arrow.names
cap_col = next((c for c in cols if c.lower() in ("caption", "text", "caption_text", "title")), None)
if cap_col is None:
    # sample first row to guess
    tbl = pf.read_row_group(0) if pf.num_row_groups else None
    print("columns sample:", {c: str(tbl.column(c)[0])[:60] for c in cols} if tbl else "?")
    cap_col = cols[-1]
print(f"using column: {cap_col}")

wukong_vocab = set()
n_rows = 0
BATCH = 20000
buf = []
def flush(buf):
    if not buf:
        return 0
    encs = tok(buf, add_special_tokens=False)["input_ids"]
    s = set()
    for ids in encs:
        s.update(ids)
    return s

for batch in pf.iter_batches(batch_size=BATCH, columns=[cap_col]):
    texts = [t.as_py() for t in batch.column(cap_col) if t.as_py() and isinstance(t.as_py(), str)]
    texts = [t for t in texts if 1 < len(t) <= 64]  # wukong filter analog: short text
    wukong_vocab |= flush(texts)
    n_rows += len(texts)
    if n_rows % 500000 < BATCH:
        print(f"  {n_rows} rows, vocab {len(wukong_vocab)}, {time.time()-t0:.0f}s", flush=True)

print(f"wukong: {n_rows} rows -> {len(wukong_vocab)} unique token ids")

# --- hypothesis test: does wukong vocab cover the COV out-of-set demands? ---
covered = cov_oos & wukong_vocab
print(f"\n=== hypothesis test ===")
print(f"COV out-of-v2 ids: {len(cov_oos)}")
print(f"covered by wukong vocab: {len(covered)} ({100*len(covered)/max(len(cov_oos),1):.1f}%)")
print(f"NOT covered: {len(cov_oos - wukong_vocab)}")
uncov = sorted(cov_oos - wukong_vocab)
print("uncovered sample:", [(tok.decode([i]), i) for i in uncov[:20]])
# position-weighted coverage (the 574 positions matter more than unique ids)
pos_cov = 0
pos_tot = 0
for t in recs:
    for i in tok.encode(t, add_special_tokens=False):
        if i not in v2:
            pos_tot += 1
            if i in wukong_vocab:
                pos_cov += 1
print(f"position-weighted wukong coverage of oos: {pos_cov}/{pos_tot} ({100*pos_cov/max(pos_tot,1):.1f}%)")

# --- v2 ∩ wukong overlap (sanity) ---
print(f"\nv2 ∩ wukong: {len(v2 & wukong_vocab)} / {len(v2)} ({100*len(v2 & wukong_vocab)/len(v2):.1f}%)")

# --- assemble v3 ---
v3 = sorted(v2 | cov_oos | wukong_vocab)
meta = {
    "n_total": len(v3),
    "sources": {
        "v2_observed_union": len(v2),
        "cov_out_of_set_500img": len(cov_oos),
        "wukong_train0_vocab": len(wukong_vocab),
        "wukong_rows": n_rows,
    },
    "note": "v2(1500-cap union) + COV-unpruned-500img out-of-set + Noah-Wukong train0 (3.2M web CN captions, CC BY-NC-SA) BPE vocab; "
            "wukong covers " + f"{100*len(covered)/max(len(cov_oos),1):.1f}% of COV oos ids",
    "ids": v3,
}
json.dump(meta, open(OUT, "w"))
print(f"\nv3 saved: {OUT}  size={len(v3)}  (v2={len(v2)}, +cov={len(cov_oos - v2)}, +wukong={len((v2 | cov_oos) - wukong_vocab | (wukong_vocab - v2))}...)")
print(f"total time {time.time()-t0:.0f}s")
