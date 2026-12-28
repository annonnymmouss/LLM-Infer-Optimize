#!/bin/bash
# Build llama.cpp at the exact revision the target GGUF was converted at.
set -x
WB=/path/to/workbench
REV=a8f8294c45076538f4509754e4c79fc51a1a486b
cd $WB

# download source tarball. If direct GitHub access is restricted from your
# network, set GH_PROXY to a mirror prefix, e.g. GH_PROXY=https://<mirror>/https://
GH_PROXY="${GH_PROXY:-}"
curl -fL --retry 5 --retry-delay 3 --connect-timeout 30 -o llama_pinned.tar.gz \
  "${GH_PROXY}https://github.com/ggml-org/llama.cpp/archive/$REV.tar.gz" || \
curl -fL --retry 5 --retry-delay 3 --connect-timeout 30 -o llama_pinned.tar.gz \
  "${GH_PROXY}https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$REV"

rm -rf llama-pinned && mkdir llama-pinned
tar xzf llama_pinned.tar.gz -C llama-pinned --strip-components=1
echo "--- verify tensor naming matches GGUF (ssm_beta_alpha) ---"
grep -rn "ssm_beta_alpha" llama-pinned/src/ | head -3

cd llama-pinned
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=121a-real 2>&1 | tail -3
cmake --build build -j 20 --target llama-server llama-cli 2>&1 | tail -5
ls -lh build/bin/llama-server build/bin/llama-cli 2>/dev/null
echo "LLAMA_PINNED_BUILD_DONE"