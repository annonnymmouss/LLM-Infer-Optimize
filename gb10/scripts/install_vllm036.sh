#!/bin/bash
# C-1: scratch host venv with vllm 0.36.0 (qwen3_5 encoder CUDA graph support).
# torch 2.14.0+cu130 aarch64 (direct wheel URL via $TORCH_WHEEL); vllm --no-deps;
# deps installed per-package from $PIP_INDEX with skip-on-failure; import check at the end.
set -u
WB=/path/to/workbench
V=$WB/venv-vllm036
PIP_INDEX="${PIP_INDEX:-https://pypi.org/simple}"
# aarch64 cu130 torch wheel is not on PyPI — point this at any mirror/direct URL:
TORCH_WHEEL="${TORCH_WHEEL:?set TORCH_WHEEL to the torch-2.14.0+cu130 cp312 aarch64 wheel URL}"
LOG=$WB/results/vllm036_install.log

rm -rf $V
python3 -m venv $V
$V/bin/pip install -q -U pip -i $PIP_INDEX

echo "== torch 2.14.0+cu130 (direct wheel) ==" | tee $LOG
$V/bin/pip install "$TORCH_WHEEL" 2>&1 | tail -1 | tee -a $LOG

echo "== vllm 0.36.0 (--no-deps) ==" | tee -a $LOG
$V/bin/pip install -q -i $PIP_INDEX --no-deps vllm==0.36.0 2>&1 | tail -1 | tee -a $LOG

echo "== torchvision/torchaudio (closest aarch64) ==" | tee -a $LOG
$V/bin/pip install -q -i $PIP_INDEX torchvision==0.29.1 torchaudio==2.11.0 2>&1 | tail -1 | tee -a $LOG

# deps from METADATA (torch family excluded), per-package, skip failures
PKGS=(
  "aiohttp>=3.14.4" "anthropic>=0.71.0" "apache-tvm-ffi==0.1.11" "blake3" "cachetools"
  "cbor2" "certifi>=2026.10.19" "cloudpickle" "compressed-tensors==0.20.1" "depyf==0.20.0"
  "einops" "fastapi[standard]>=0.133.0,<0.137.0" "fastsafetensors>=0.3.3" "filelock>=4.2.4"
  "flashinfer-python==0.7.6.post1" "huggingface_hub>=2.6.0" "humming-kernels[cu13]==0.1.20"
  "ijson" "instanttensor>=0.2.2" "jsonschema>=4.23.0" "lark==1.2.2" "llguidance>=1.7.0,<1.8.0"
  "mcp>=2.2.0,<3.0.0" "meteorjson>=3.13.0,<4" "mistral_common[image]>=1.13.0"
  "model-hosting-container-standards>=0.1.14,<1.0.0" "msgspec" "multidict>=6.9.1" "ninja"
  "numba==0.65.0" "numpy" "nvidia-cudnn-frontend>=1.33.0" "nvidia-cutlass-dsl[cu13]==4.8.0"
  "nvtx==0.2.15" "openai>=2.25.0" "opencv-python-headless>=4.13.0"
  "opentelemetry-api>=1.45.1" "opentelemetry-exporter-otlp>=1.45.1" "opentelemetry-sdk>=1.45.1"
  "opentelemetry-semantic-conventions-ai>=0.4.1" "oss-harmony>=0.0.11" "outlines_core==0.2.14"
  "partial-json-parser" "pillow>=13.0.0" "prometheus_client>=0.18.0"
  "prometheus-fastapi-instrumentator>=8.0.0" "protobuf>=5.29.6" "psutil" "pybase64"
  "py-cpuinfo" "pydantic>=2.12.0" "python-json-logger" "pyyaml" "pyzmq>=25.0.0"
  "quack-kernels==0.6.5" "regex" "requests>=2.33.0" "safetensors>=0.6.2" "sentencepiece"
  "setproctitle" "setuptools>=78.1.1,<81.0.0" "six>=1.16.0" "starlette>=1.0.1"
  "tiktoken>=0.6.0" "tilelang==0.1.12" "tokenizers>=0.23.3" "tokenspeed-mla==2.0.3"
  "transformers>=5.18.0,<5.28.0" "typing_extensions>=4.10" "urllib3>=2.0.0" "watchfiles"
  "xgrammar==0.2.9"
)
FAILED=()
for p in "${PKGS[@]}"; do
  if ! $V/bin/pip install -q -i $PIP_INDEX "$p" >>$LOG 2>&1; then
    FAILED+=("$p")
  fi
done
echo "== failed packages (${#FAILED[@]}) ==" | tee -a $LOG
printf '%s\n' "${FAILED[@]:-none}" | tee -a $LOG

echo "== import verification ==" | tee -a $LOG
$V/bin/python - <<'EOF' 2>&1 | tee -a $LOG
import torch, vllm
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("vllm", vllm.__version__)
try:
    from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration as M
    from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration as P
    print("qwen3_5 inherits qwen3_vl:", issubclass(M, P))
    print("encoder CG config method:", hasattr(M, "get_encoder_cudagraph_config"))
except Exception as e:
    print("model import issue:", repr(e)[:200])
EOF
echo "VLLM036_INSTALL_DONE"