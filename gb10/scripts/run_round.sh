#!/bin/bash
# One benchmark round: GPU gate -> [monitor + metrics] -> bench_client -> results JSON.
# Multi-GPU adaptation: BENCH_GPU env selects which GPU the
# gate/monitor watch (parallel benches on 2 GPUs need isolation).
# Usage: BENCH_GPU=<n> run_round.sh <engine> <quant> <port> <concurrency> <pattern> [bench_client extra args...]
set -u
ENGINE=$1; QUANT=$2; PORT=$3; C=$4; PATTERN=$5; shift 5
WB=/path/to/workbench
VENV=$WB/venv
OUT=$WB/results/bench_${ENGINE}_${QUANT}_c${C}_${PATTERN}.json
BASE=$(basename "$OUT" .json)
PROF=$WB/results/profile
mkdir -p "$PROF"

GPU_OPT=()
[ -n "${BENCH_GPU:-}" ] && GPU_OPT=(--gpu "$BENCH_GPU")

# gate: wait for target GPU idle, skip round on timeout
if ! python3 $WB/scripts/gpu_gate.py "${GPU_OPT[@]}" --max-wait 600; then
  echo "{\"skipped\": true, \"reason\": \"gate_timeout_busy\", \"engine\": \"$ENGINE\", \"quant\": \"$QUANT\", \"concurrency\": $C, \"pattern\": \"$PATTERN\"}" > "$OUT"
  echo "GATE_TIMEOUT: round skipped, marker written"
  exit 3
fi

# start GPU monitor
python3 $WB/scripts/gpu_monitor.py --output "$PROF/${BASE}_mon.jsonl" --interval 0.5 "${GPU_OPT[@]}" &
MONPID=$!

# engine metrics snapshot before
curl -s --max-time 5 "http://localhost:$PORT/metrics" > "$PROF/${BASE}_metrics_before.txt" 2>/dev/null || true

$VENV/bin/python $WB/scripts/bench_client.py \
  --base-url "http://localhost:$PORT" \
  --model target \
  --images-dir $WB/data/images \
  --concurrency $C --pattern $PATTERN \
  --rounds 3 --warmup 20 \
  --engine "$ENGINE" --quant "$QUANT" \
  --output "$OUT" "$@"
RC=$?

# engine metrics snapshot after + stop monitor
curl -s --max-time 5 "http://localhost:$PORT/metrics" > "$PROF/${BASE}_metrics_after.txt" 2>/dev/null || true
kill $MONPID 2>/dev/null; wait $MONPID 2>/dev/null

echo "round done rc=$RC -> $OUT (profile: $PROF/${BASE}_mon.jsonl)"
exit $RC