#!/usr/bin/env python3
"""Benchmark an OpenAI-compatible VLM server on product-image captioning.

Patterns (per user requirement: worst case vs average case):
  burst     - closed-loop waves: C requests fired SIMULTANEOUSLY (worst case:
              image preprocess / prefill / decode all overlap maximally)
  staggered - closed-loop: C workers, each sends the next request as soon as
              its previous one returns (natural staggering; standard "C并发")
  poisson   - open-loop: random (exponential) inter-arrival times with mean
              --arrival-ms, in-flight capped at 4*C (random-interval traffic)

All images are base64-preloaded at startup so client-side encoding does not
skew measured latency. Output: JSON with per-round and aggregate stats.
"""
import argparse
import asyncio
import base64
import json
import random
import statistics
import time
from pathlib import Path

import aiohttp

PROMPT = ("请观察这张商品图,用一句简洁的中文描述商品主体及其关键可见属性"
          "(如品类、颜色、材质、款式),不要编造图中没有的信息。")


def pct(sorted_vals, p):
    if not sorted_vals:
        return None
    k = min(len(sorted_vals) - 1, max(0, int(round(p / 100 * (len(sorted_vals) + 1))) - 1))
    return sorted_vals[k]


def summarize(records, wall):
    ok = [r for r in records if r["ok"]]
    lat = sorted(r["latency"] for r in ok)
    toks = [r.get("completion_tokens") or 0 for r in ok if r.get("completion_tokens")]
    return {
        "n": len(records),
        "ok": len(ok),
        "fail": len(records) - len(ok),
        "success_rate": round(len(ok) / len(records), 4) if records else 0,
        "latency_mean_ms": round(statistics.mean(lat) * 1000, 1) if lat else None,
        "latency_p50_ms": round(pct(lat, 50) * 1000, 1) if lat else None,
        "latency_p90_ms": round(pct(lat, 90) * 1000, 1) if lat else None,
        "latency_p95_ms": round(pct(lat, 95) * 1000, 1) if lat else None,
        "latency_p99_ms": round(pct(lat, 99) * 1000, 1) if lat else None,
        "latency_max_ms": round(max(lat) * 1000, 1) if lat else None,
        "wall_s": round(wall, 2),
        "throughput_img_s": round(len(ok) / wall, 2) if wall > 0 else None,
        "completion_tokens_mean": round(statistics.mean(toks), 1) if toks else None,
        "errors": [r.get("err") for r in records if not r["ok"]][:3],
    }


async def one_request(session, url, model, img_b64, args):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            {"type": "text", "text": PROMPT},
        ]}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "presence_penalty": args.presence_penalty,
        "stream": False,
    }
    if args.extra_json:
        body.update(json.loads(args.extra_json))
    t0 = time.perf_counter()
    try:
        async with session.post(url, json=body,
                                timeout=aiohttp.ClientTimeout(total=args.timeout)) as r:
            data = await r.json()
        t1 = time.perf_counter()
        if r.status != 200:
            return {"ok": False, "latency": t1 - t0, "t0": t0, "t1": t1,
                    "err": f"HTTP {r.status}: {str(data)[:160]}"}
        usage = data.get("usage") or {}
        rec = {"ok": True, "latency": t1 - t0, "t0": t0, "t1": t1,
               "completion_tokens": usage.get("completion_tokens")}
        if args.save_texts:
            try:
                rec["text"] = data["choices"][0]["message"]["content"]
            except Exception:
                rec["text"] = None
        return rec
    except Exception as e:
        t1 = time.perf_counter()
        return {"ok": False, "latency": t1 - t0, "t0": t0, "t1": t1, "err": repr(e)[:160]}


async def run_burst(session, url, model, imgs, C, args):
    """Waves of C simultaneous requests."""
    records = []
    for i in range(0, len(imgs), C):
        wave = imgs[i:i + C]
        ev = asyncio.Event()

        async def task(b64, ev):
            await ev.wait()
            return await one_request(session, url, model, b64, args)

        tasks = [asyncio.create_task(task(b, ev)) for b in wave]
        ev.set()  # release all at once
        records.extend(await asyncio.gather(*tasks))
    return records


async def run_staggered(session, url, model, imgs, C, args):
    """Closed-loop: C workers, each pulls the next image when free."""
    records = []
    queue = asyncio.Queue()
    for b in imgs:
        queue.put_nowait(b)

    async def worker():
        while True:
            try:
                b = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            records.append(await one_request(session, url, model, b, args))

    await asyncio.gather(*[asyncio.create_task(worker()) for _ in range(C)])
    return records


async def run_poisson(session, url, model, imgs, C, args):
    """Open-loop: exponential inter-arrival (mean=args.arrival_ms), cap 4*C in flight."""
    records = []
    sem = asyncio.Semaphore(4 * C)

    async def bounded(b):
        async with sem:
            return await one_request(session, url, model, b, args)

    tasks = []
    rng = random.Random(args.seed)
    mean_s = max(args.arrival_ms, 1) / 1000.0
    for b in imgs:
        await asyncio.sleep(rng.expovariate(1.0 / mean_s))
        tasks.append(asyncio.create_task(bounded(b)))
    records = list(await asyncio.gather(*tasks))
    return records


async def run_poisson_flush(session, url, model, imgs, C, args):
    """Open-loop poisson arrivals + gateway micro-batch window:
    arrivals are buffered for --flush-ms (wall) then released as one
    synchronized wave. Latency = completion - arrival (buffer wait included,
    i.e. gateway-side buffering-window semantics). Waves overlap (flusher never
    blocks)."""
    records = []
    rng = random.Random(args.seed)
    mean_s = max(args.arrival_ms, 1) / 1000.0
    W = max(args.flush_ms, 1) / 1000.0
    buf = []
    wave_tasks = []

    def release():
        if not buf:
            return
        wave, buf[:] = buf[:], []
        ev = asyncio.Event()

        async def task(arr, b64):
            await ev.wait()
            r = await one_request(session, url, model, b64, args)
            r["latency"] = r["t1"] - arr  # include buffer wait
            records.append(r)

        ts = [asyncio.create_task(task(a, b)) for a, b in wave]
        ev.set()
        wave_tasks.extend(ts)

    async def flusher():
        while True:
            await asyncio.sleep(W)
            release()

    ft = asyncio.create_task(flusher())
    for b in imgs:
        await asyncio.sleep(rng.expovariate(1.0 / mean_s))
        buf.append((time.perf_counter(), b))
    # let the final window close, then drain
    await asyncio.sleep(W + 0.2)
    ft.cancel()
    release()
    await asyncio.gather(*wave_tasks)
    return records


async def run_poisson_paced(session, url, model, imgs, C, args):
    """Open-loop poisson arrivals + paced wave admission (gateway shaping):
    requests buffer; every --pace-ms the admission loop releases up to
    --pace-k buffered requests as one synchronized wave, but never lets
    in-flight exceed --pace-k. Latency = completion - arrival (buffer wait
    included). Bounds overlap that made plain poisson_flush neutral."""
    records = []
    rng = random.Random(args.seed)
    mean_s = max(args.arrival_ms, 1) / 1000.0
    K = max(args.pace_k, 1)
    T = max(args.pace_ms, 1) / 1000.0
    buf = []
    inflight = [0]
    wave_tasks = []

    def release_wave():
        if not buf or inflight[0] >= K:
            return
        take = min(len(buf), K - inflight[0])
        wave, buf[:] = buf[:take], buf[take:]
        ev = asyncio.Event()

        async def task(arr, b64):
            try:
                r = await one_request(session, url, model, b64, args)
                r["latency"] = r["t1"] - arr
                records.append(r)
            finally:
                inflight[0] -= 1

        inflight[0] += take
        ts = [asyncio.create_task(task(a, b)) for a, b in wave]
        ev.set()
        wave_tasks.extend(ts)

    async def admissions():
        while True:
            await asyncio.sleep(T)
            release_wave()

    ft = asyncio.create_task(admissions())
    for b in imgs:
        await asyncio.sleep(rng.expovariate(1.0 / mean_s))
        buf.append((time.perf_counter(), b))
    # drain: keep admitting (respecting K) until everything is done
    deadline = time.perf_counter() + 180
    while (buf or inflight[0]) and time.perf_counter() < deadline:
        await asyncio.sleep(T / 2)
        release_wave()
    ft.cancel()
    await asyncio.gather(*wave_tasks)
    return records


async def main_async(args):
    # preload images
    paths = sorted(Path(args.images_dir).glob("*.jpg"))
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        raise SystemExit(f"no images in {args.images_dir}")
    imgs_b64 = [base64.b64encode(p.read_bytes()).decode() for p in paths]
    print(f"loaded {len(imgs_b64)} images", flush=True)

    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    conn = aiohttp.TCPConnector(limit=max(args.concurrency * 4, 32))
    out = {"config": vars(args), "rounds": [], "records": []}

    async with aiohttp.ClientSession(connector=conn) as session:
        # health probe
        try:
            async with session.get(args.base_url.rstrip("/") + "/health",
                                   timeout=aiohttp.ClientTimeout(total=5)) as r:
                print(f"health: {r.status}", flush=True)
        except Exception as e:
            print(f"health probe failed: {e!r}", flush=True)

        # warmup (discarded)
        if args.warmup > 0:
            warm = imgs_b64[: args.warmup]
            await run_staggered(session, url, args.model, warm, args.concurrency, args)
            print(f"warmup done ({len(warm)} requests)", flush=True)

        runner = {"burst": run_burst, "staggered": run_staggered, "poisson": run_poisson,
                  "poisson_flush": run_poisson_flush, "poisson_paced": run_poisson_paced}[args.pattern]
        for rd in range(args.rounds):
            t0 = time.perf_counter()
            records = await runner(session, url, args.model, imgs_b64, args.concurrency, args)
            wall = time.perf_counter() - t0
            s = summarize(records, wall)
            s["round"] = rd
            out["rounds"].append(s)
            out["records"].extend(records)
            print(f"round {rd}: ok={s['ok']}/{s['n']} "
                  f"mean={s['latency_mean_ms']}ms p50={s['latency_p50_ms']}ms "
                  f"p95={s['latency_p95_ms']}ms tput={s['throughput_img_s']}img/s "
                  f"wall={s['wall_s']}s", flush=True)

        # aggregate over rounds (latency stats pooled; throughput per round mean)
        all_recs = out["records"]
        lat = sorted(r["latency"] for r in all_recs if r["ok"])
        tputs = [r["throughput_img_s"] for r in out["rounds"] if r["throughput_img_s"]]
        out["aggregate"] = {
            "n": len(all_recs),
            "ok": len(lat),
            "fail": len(all_recs) - len(lat),
            "latency_mean_ms": round(statistics.mean(lat) * 1000, 1),
            "latency_p50_ms": round(pct(lat, 50) * 1000, 1),
            "latency_p90_ms": round(pct(lat, 90) * 1000, 1),
            "latency_p95_ms": round(pct(lat, 95) * 1000, 1),
            "latency_p99_ms": round(pct(lat, 99) * 1000, 1),
            "latency_max_ms": round(max(lat) * 1000, 1),
            "throughput_img_s_mean": round(statistics.mean(tputs), 2) if tputs else None,
            "success_rate": round(len(lat) / len(all_recs), 4) if all_recs else 0,
        }
        print("AGGREGATE:", json.dumps(out["aggregate"], ensure_ascii=False), flush=True)

    with open(args.output, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"saved -> {args.output}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--pattern", choices=["burst", "staggered", "poisson", "poisson_flush", "poisson_paced"], default="staggered")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="use only first N images (0=all)")
    ap.add_argument("--max-tokens", type=int, default=70)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--presence-penalty", type=float, default=1.5)
    ap.add_argument("--arrival-ms", type=float, default=250.0, help="poisson mean inter-arrival")
    ap.add_argument("--flush-ms", type=float, default=50.0, help="poisson_flush: gateway micro-batch window")
    ap.add_argument("--pace-k", type=int, default=16, help="poisson_paced: in-flight cap / wave size")
    ap.add_argument("--pace-ms", type=float, default=100.0, help="poisson_paced: admission tick")
    ap.add_argument("--extra-json", default="", help="engine-specific extra body fields (JSON)")
    ap.add_argument("--save-texts", action="store_true", help="store response text in records (quality checks)")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--engine", default="unknown")
    ap.add_argument("--quant", default="unknown")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()