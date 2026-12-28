#!/bin/bash
# Full benchmark suite for one engine config: 7 sub-runs.
#   C=1:  burst (== staggered == poisson at C=1)
#   C=4:  burst + staggered + poisson
#   C=16: burst + staggered + poisson
# poisson arrival rate adapts: mean inter-arrival = 1250 * W_C / C  (ms),
# i.e. offered load = 80% of the staggered-mode throughput at concurrency C
# (W_C = measured mean latency at concurrency C).
# Usage: run_suite.sh <engine> <quant> <port> <extra_body_json>
set -u
ENGINE=$1; QUANT=$2; PORT=$3; EXTRA=$4
WB=/path/to/workbench

R() {
  local C=$1 P=$2; shift 2
  local out=$WB/results/bench_${ENGINE}_${QUANT}_c${C}_${P}.json
  if python3 -c "import json,sys; json.load(open(sys.argv[1]))['aggregate']" "$out" 2>/dev/null; then
    echo "SKIP (exists): $out"; return 0
  fi
  bash $WB/scripts/run_round.sh "$ENGINE" "$QUANT" "$PORT" "$C" "$P" "$@" || echo "WARN: round $ENGINE/$QUANT C=$C $P failed or gate-skipped"
}

get_mean() {
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['aggregate']['latency_mean_ms'])" "$1" 2>/dev/null || echo ""
}

# --- concurrency 1 ---
R 1 burst --extra-json "$EXTRA" --rounds 3

# --- concurrency 4 ---
R 4 burst --extra-json "$EXTRA" --rounds 3
R 4 staggered --extra-json "$EXTRA" --rounds 2
W4=$(get_mean $WB/results/bench_${ENGINE}_${QUANT}_c4_staggered.json)
if [ -n "$W4" ]; then
  ARR4=$(python3 -c "print(round(1.25*$W4/4,1))")
  echo "poisson C4: W4=${W4}ms arrival-ms=${ARR4}"
  R 4 poisson --extra-json "$EXTRA" --rounds 2 --arrival-ms "$ARR4"
fi

# --- concurrency 16 ---
R 16 burst --extra-json "$EXTRA" --rounds 3
R 16 staggered --extra-json "$EXTRA" --rounds 2
W16=$(get_mean $WB/results/bench_${ENGINE}_${QUANT}_c16_staggered.json)
if [ -n "$W16" ]; then
  ARR16=$(python3 -c "print(round(1.25*$W16/16,1))")
  echo "poisson C16: W16=${W16}ms arrival-ms=${ARR16}"
  R 16 poisson --extra-json "$EXTRA" --rounds 2 --arrival-ms "$ARR16"
fi

echo "SUITE_DONE $ENGINE $QUANT"