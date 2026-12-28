#!/usr/bin/env python3
"""lm_head logits GEMM microbenchmark — RTX 4090 adaptation of gb10 bench_lmhead.py.

Shapes: M in {1, 16, 600} (decode batch / C16 decode / prefill), N=248320 (vocab), K=1024.
Paths: BF16 matmul (current), FP8 _scaled_mm (Ada sm_89 native FP8), kernel-name capture.
Adds: empirical memory-bandwidth measurement (4090 ~1008 GB/s nominal; 48G modded card may differ)
so the mem-floor column uses measured BW, not a constant.
"""
import time
import torch

N, K = 248320, 1024
torch.manual_seed(0)


def bench(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1000


def kernel_names(fn, label):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    names = []
    for e in prof.key_averages():
        if e.self_device_time_total > 0:
            names.append((e.key[:90], e.self_device_time_total))
    names.sort(key=lambda x: -x[1])
    print(f"  [{label}] kernels:")
    for k, us in names[:4]:
        print(f"    {us:8.0f} us  {k}")


def measure_bw():
    """Empirical device bandwidth: 1GB copy (read+write => 2x bytes moved)."""
    a = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device="cuda")  # 512MB
    b = torch.empty_like(a)
    t = bench(lambda: b.copy_(a), iters=20, warmup=5)
    bw = 2 * a.numel() / (t / 1000) / 1e9  # GB/s
    return bw


def main():
    print(f"torch {torch.__version__}, device {torch.cuda.get_device_name(0)}")
    bw = measure_bw()
    print(f"measured copy bandwidth: {bw:.0f} GB/s (nominal 4090 = 1008)")
    W = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
    print(f"lm_head weight BF16: {W.numel()*2/1e6:.0f} MB")

    for M in [1, 16, 600]:
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        t = bench(lambda: x @ W.t())
        print(f"BF16 M={M:4d}: {t:7.2f} ms  (mem-floor {W.numel()*2/bw/1e9*1000:.2f} ms)")
        if M == 1:
            kernel_names(lambda: x @ W.t(), f"BF16 M={M}")

    # FP8 path (mat2 must be [K,N] col-major = W.t() with W [N,K] row-major)
    try:
        W8 = W.to(torch.float8_e4m3fn)          # [N,K] row-major
        W8t = W8.t()                             # [K,N] col-major view
        s1 = torch.tensor(1.0, device="cuda")
        for M in [1, 16, 600]:
            x8 = torch.randn(M, K, device="cuda").to(torch.float8_e4m3fn)
            fn = lambda: torch._scaled_mm(x8, W8t, scale_a=s1, scale_b=s1, out_dtype=torch.bfloat16)
            t = bench(fn)
            print(f"FP8  M={M:4d}: {t:7.2f} ms  (mem-floor {W.numel()/bw/1e9*1000:.2f} ms)")
            if M == 1:
                kernel_names(fn, f"FP8 M={M}")
    except Exception as e:
        print("FP8 path failed:", repr(e)[:200])

    # sustained BF16 M=1 (serving-environment behavior check)
    import subprocess
    x = torch.randn(1, K, dtype=torch.bfloat16, device="cuda")
    fn = lambda: x @ W.t()
    for _ in range(50):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    clocks = []
    for i in range(600):
        fn()
        if i % 100 == 99:
            torch.cuda.synchronize()
            clocks.append(subprocess.run(
                ["nvidia-smi", "-i", "0", "--query-gpu=clocks.sm,power.draw,temperature.gpu",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip())
    torch.cuda.synchronize()
    avg = (time.time() - t0) / 600 * 1000
    print(f"BF16 M=1 sustained(600 iters): {avg:.2f} ms/iter")
    print("clocks/power/temp during sustain:", clocks)


if __name__ == "__main__":
    main()