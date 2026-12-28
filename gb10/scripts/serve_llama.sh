#!/bin/bash
# Launch <model> GGUF on a local llama.cpp build (official flags from HF README).
# Usage: serve_llama.sh <gguf_dir> [port] [bin_dir] [extra args...]
set -e
GGUF_DIR=$1
PORT=${2:-8300}
MDIR=${MDIR:-your-model-name}
BIN=${3:-/path/to/llama.cpp/build/bin}
shift 3 2>/dev/null || shift $# || true
EXTRA="$@"

NAME=target-llama
# kill any previous instance on this port
pids=$(pgrep -f "llama-serve[r].*--port $PORT" || true)
[ -n "$pids" ] && kill $pids 2>/dev/null && sleep 2

nohup $BIN/llama-server \
  -m "$GGUF_DIR/$MDIR-GGUF.gguf" \
  --mmproj "$GGUF_DIR/mmproj-F16.gguf" \
  --alias target \
  --jinja --reasoning off \
  -ngl 99 -c 32768 --parallel 16 \
  --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 \
  --presence-penalty 1.5 --repeat-penalty 1.0 \
  --host 0.0.0.0 --port "$PORT" \
  $EXTRA > /path/to/workbench/results/llama_server.log 2>&1 &
echo "started $NAME pid=$! on port $PORT (bin: $BIN)"
echo "logs: tail -f /path/to/workbench/results/llama_server.log"