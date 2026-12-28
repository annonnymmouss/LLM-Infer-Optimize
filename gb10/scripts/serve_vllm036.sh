#!/bin/bash
# Serve <model> with host venv vllm 0.36.0 (encoder CG capable).
# Usage: serve_vllm036.sh [port] [model_name: nvfp4|nvfp4-untie|...] [extra vllm args...]
set -u
WB=/path/to/workbench
MDIR=${MDIR:-your-model-name}   # model directory name under $WB/models
PORT=${1:-8100}
MODEL_NAME=${2:-nvfp4}
shift 2 2>/dev/null || shift $# || true
# remaining "$@" = extra vllm args, passed through verbatim below
case "$MODEL_NAME" in
  nvfp4)       MODEL=$WB/models/$MDIR-NVFP4 ;;
  nvfp4-untie) MODEL=$WB/models/$MDIR-NVFP4-untie ;;
  bf16)        MODEL=$WB/models/$MDIR ;;
  *) echo "unknown model $MODEL_NAME"; exit 2 ;;
esac
V=$WB/venv-vllm036/bin

# host lacks python3.12-dev; triton JIT needs the extracted headers
export CPATH=$WB/deps/python3.12:$WB/deps
export HF_HUB_OFFLINE=1
export VLLM_LOGGING_LEVEL=INFO
# OOM guards (first 0.36 start was OOM-killed alongside co-located service):
export TORCHINDUCTOR_COMPILE_THREADS=2
export VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=$WB/fi_cache
# RAM precheck: need >= 40GB free before starting
AVAIL_GB=$(LC_ALL=C free --giga | awk '/^Mem:/{print $7}')
if [ "${AVAIL_GB:-0}" -lt 40 ]; then
  echo "ABORT: only ${AVAIL_GB}GB RAM available (<40GB) — OOM risk with co-located service coexisting"
  exit 1
fi
echo "RAM precheck OK: ${AVAIL_GB}GB available"

pids=$(pgrep -f "venv-vllm036/bin/pytho[n] -m vllm" || true)
[ -n "$pids" ] && kill $pids 2>/dev/null && sleep 5
# also free the port if still held
if ss -tln 2>/dev/null | grep -q ":$PORT "; then
  echo "WARN: port $PORT still held:"; ss -tlnp 2>/dev/null | grep ":$PORT " | head -1
fi

nohup $V/python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name target \
  --gpu-memory-utilization 0.15 \
  --kv-cache-memory 3221225472 \
  --max-model-len 8192 \
  --no-enable-prefix-caching \
  --mm-processor-cache-gb 0 \
  --reasoning-parser qwen3 \
  --mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":524288}}' \
  --host 0.0.0.0 --port $PORT \
  "$@" > $WB/results/vllm036_server.log 2>&1 &
echo "started vllm036 on port $PORT pid=$!"
echo "logs: tail -f $WB/results/vllm036_server.log"