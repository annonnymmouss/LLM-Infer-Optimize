#!/usr/bin/env python3
"""GPU busy gate for benchmark rounds.

Polls nvidia-smi GPU utilization. "Busy" = util > threshold for `consecutive`
consecutive samples. On platforms with a co-located inference service (e.g.,
unified-memory machines), resident memory makes memory-usage unusable as a busy
signal — utilization is the reliable one.

Exit 0: GPU idle (proceed with benchmark).
Exit 1: still busy after --max-wait seconds (caller should mark round skipped).
"""
import argparse
import subprocess
import sys
import time


def get_util(gpu=None):
    """GPU utilization: single GPU (-i) if given, else max across GPUs. None if unreadable.

    Multi-GPU adaptation: with 2 dedicated GPUs running parallel benches,
    the gate must only watch the GPU under test, not the max of both.
    """
    cmd = ["nvidia-smi"]
    if gpu is not None:
        cmd += ["-i", str(gpu)]
    cmd += ["--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return None
    vals = []
    for line in out.strip().splitlines():
        try:
            vals.append(float(line.strip().split(",")[0]))
        except ValueError:
            pass
    return max(vals) if vals else None


def is_busy(threshold, interval, consecutive, gpu=None):
    streak = 0
    for i in range(consecutive):
        u = get_util(gpu)
        if u is None:
            return False  # unreadable -> assume idle, don't block forever
        if u > threshold:
            streak += 1
        else:
            streak = 0
        if i + 1 < consecutive:
            time.sleep(interval)
    return streak >= consecutive


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=None, help="GPU index to watch (default: max across all)")
    ap.add_argument("--threshold", type=float, default=5.0, help="util %% above which GPU counts as busy")
    ap.add_argument("--interval", type=float, default=2.0, help="seconds between samples")
    ap.add_argument("--consecutive", type=int, default=3, help="consecutive busy samples to declare busy")
    ap.add_argument("--max-wait", type=float, default=600.0, help="give up after this many seconds")
    ap.add_argument("--recheck", type=float, default=5.0, help="seconds between busy re-checks")
    a = ap.parse_args()

    t0 = time.time()
    while True:
        if not is_busy(a.threshold, a.interval, a.consecutive, a.gpu):
            waited = time.time() - t0
            u = get_util(a.gpu)
            print(f"gate: idle (util={u}%), waited {waited:.0f}s", flush=True)
            sys.exit(0)
        if time.time() - t0 >= a.max_wait:
            u = get_util(a.gpu)
            print(f"gate: TIMEOUT busy after {a.max_wait:.0f}s (util={u}%)", flush=True)
            sys.exit(1)
        u = get_util(a.gpu)
        print(f"gate: busy (util={u}%), waiting... {time.time()-t0:.0f}s elapsed", flush=True)
        time.sleep(a.recheck)


if __name__ == "__main__":
    main()