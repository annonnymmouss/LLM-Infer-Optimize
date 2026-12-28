#!/bin/bash
# Quality-check pass: fixed 40-image subset, C=1, save caption texts.
# Usage: run_quality.sh <config_name> <port> <extra_body_json> [limit]
set -u
NAME=$1; PORT=$2; EXTRA=$3; LIMIT=${4:-40}
WB=/path/to/workbench
VENV=$WB/venv
mkdir -p $WB/results/quality

python3 $WB/scripts/gpu_gate.py ${BENCH_GPU:+--gpu $BENCH_GPU} --max-wait 600 || echo "WARN: gate timeout, quality run anyway (not latency-sensitive)"

$VENV/bin/python $WB/scripts/bench_client.py \
  --base-url "http://localhost:$PORT" --model target \
  --images-dir $WB/data/images \
  --concurrency 1 --pattern staggered --rounds 1 --warmup 0 \
  --limit $LIMIT --save-texts \
  --extra-json "$EXTRA" \
  --engine quality --quant "$NAME" \
  --output $WB/results/quality/${NAME}.json
echo "QUALITY_DONE $NAME"