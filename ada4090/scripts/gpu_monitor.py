#!/usr/bin/env python3
"""GPU contention monitor (multi-GPU adaptation of the gb10 gpu_monitor.py).

Samples every --interval seconds until killed (or --duration), writes JSONL:
  {t, gpu_util_pct, gpu_mem_util_pct, sm_clock_mhz, mem_clock_mhz, power_w, temp_c}

Changes vs gb10 original:
  - --gpu N: watch a single GPU (parallel benches on 2 local GPUs need isolation)
  - co-located service CPU tracking removed: GPUs are dedicated to this task;
    unexpected contention is caught via util/clock anomalies in post-analysis.
"""
import argparse
import json
import os
import subprocess
import time


def gpu_sample(gpu=None):
    """Lenient parse: some fields may report N/A; keep whatever parses."""
    cmd = ["nvidia-smi"]
    if gpu is not None:
        cmd += ["-i", str(gpu)]
    cmd += ["--query-gpu=utilization.gpu,utilization.memory,clocks.sm,clocks.mem,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=8).stdout.strip()
        names = ["gpu_util_pct", "gpu_mem_util_pct", "sm_clock_mhz",
                 "mem_clock_mhz", "power_w", "temp_c"]
        rec = {}
        for name, val in zip(names, out.split(",")):
            try:
                rec[name] = float(val.strip())
            except ValueError:
                pass
        return rec
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--duration", type=float, default=0, help="0 = run until killed")
    a = ap.parse_args()

    t_end = time.time() + a.duration if a.duration > 0 else None

    os.makedirs(os.path.dirname(a.output), exist_ok=True)
    with open(a.output, "w") as f:
        while True:
            time.sleep(a.interval)
            now = time.time()
            rec = {"t": round(now, 3)}
            rec.update(gpu_sample(a.gpu))
            f.write(json.dumps(rec) + "\n")
            if t_end and now >= t_end:
                break


if __name__ == "__main__":
    main()