#!/bin/bash
# Launch <model> on SGLang (host venv, torch cu130 aarch64).
# Usage: serve_sglang.sh <model_dir> [port] [mem_fraction] [extra args...]
set -e
MODEL=$1
PORT=${2:-8200}
MEM=${3:-0.25}
shift 3 2>/dev/null || shift $# || true
EXTRA="$@"

V=/path/to/workbench/venv-sglang
NAME=target-sglang
# host lacks python3.12-dev; triton JIT-compiles driver.c against container-extracted headers
export CPATH=/path/to/workbench/deps/python3.12:/path/to/workbench/deps

nohup $V/bin/python -m sglang.launch_server \
  --model-path "$MODEL" --served-model-name target \
  --tp-size 1 --mem-fraction-static "$MEM" --context-length 8192 \
  --reasoning-parser qwen3 --disable-radix-cache \
  --host 0.0.0.0 --port "$PORT" \
  $EXTRA > /path/to/workbench/results/sglang_server.log 2>&1 &
echo "started $NAME pid=$! on port $PORT"
echo "logs: tail -f /path/to/workbench/results/sglang_server.log"