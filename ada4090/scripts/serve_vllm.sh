#!/bin/bash
# Serve <model> with local x64 venv (vllm 0.36.0).
# Adapted from gb10 serve_vllm036.sh for a dual-GPU RTX 4090 machine (sm_89).
# Ada notes: NVFP4 unsupported (Blackwell-only) -> bf16|fp8|gptq only.
# Usage: serve_vllm.sh <port> <bf16|fp8|gptq> <gpu_index> [default|vis512] [extra vllm args...]
set -u
WB=/path/to/workbench
MDIR=${MDIR:-your-model-name}   # model directory name under $WB/models
PORT=${1:-8100}
MODEL_NAME=${2:-bf16}
GPU=${3:-1}
VIS=${4:-default}
if [ $# -gt 4 ]; then shift 4; else shift $#; fi
# remaining "$@" = extra vllm args, passed through verbatim below
case "$MODEL_NAME" in
  bf16) MODEL=$WB/models/$MDIR ;;
  fp8)  MODEL=$WB/models/$MDIR-FP8 ;;
  gptq) MODEL=$WB/models/$MDIR-GPTQ ;;
  *) echo "unknown model $MODEL_NAME (sm_89 Ada: nvfp4 unsupported)"; exit 2 ;;
esac
V=$WB/venv/bin

export HF_HUB_OFFLINE=1
export VLLM_LOGGING_LEVEL=INFO
# OOM guards (GB10 lesson B-2: torch.compile workers + reservation叠加 can OOM box)
export TORCHINDUCTOR_COMPILE_THREADS=2
export VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=$WB/fi_cache
mkdir -p "$WB/fi_cache" "$WB/results"
# RAM precheck: >= 25GB free per instance (local box has 94GB avail; 2 parallel instances OK)
AVAIL_GB=$(LC_ALL=C free --giga | awk '/^Mem:/{print $7}')
if [ "${AVAIL_GB:-0}" -lt 25 ]; then
  echo "ABORT: only ${AVAIL_GB}GB RAM available (<25GB) - OOM risk"; exit 1
fi
echo "RAM precheck OK: ${AVAIL_GB}GB available; target GPU=$GPU"

# kill previous server for this port (pattern must match actual cmdline, GB10 lesson B-3.3)
pids=$(pgrep -f "$WB/venv/bin/pytho[n].*--port $PORT" || true)
[ -n "$pids" ] && kill $pids 2>/dev/null && sleep 5
if ss -tln 2>/dev/null | grep -q ":$PORT "; then
  echo "WARN: port $PORT still held:"; ss -tlnp 2>/dev/null | grep ":$PORT " | head -1
fi

VIS_ARGS=()
case "$VIS" in
  vis512)  VIS_ARGS=(--mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":524288}}') ;;
  default) ;;
  *) echo "unknown vis budget '$VIS' (default|vis512)"; exit 2 ;;
esac

export CUDA_VISIBLE_DEVICES=$GPU
LOG=$WB/results/vllm_${MODEL_NAME}_${VIS}_gpu${GPU}_p${PORT}.log
nohup ${CPU_TASKSET:-} "$V/python" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name target \
  --gpu-memory-utilization 0.30 \
  --max-model-len 8192 \
  --no-enable-prefix-caching \
  --mm-processor-cache-gb 0 \
  --reasoning-parser qwen3 \
  "${VIS_ARGS[@]}" \
  --host 0.0.0.0 --port "$PORT" \
  "$@" > "$LOG" 2>&1 &
echo "started vllm $MODEL_NAME vis=$VIS on port $PORT gpu $GPU pid=$!"
echo "logs: tail -f $LOG"