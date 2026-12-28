# GB10 平台复现步骤

占位约定：`$WB` = 工作目录根（含 models/ data/ scripts/ venv/）。
本文引用的可执行资产随仓库收录于 `gb10/scripts/`（索引见其 README.md）；
下文命令中 `scripts/` 即 `$WB` 下的脚本目录——从仓库复制过去或软链均可。
平台：NVIDIA GB10（DGX Spark 级，aarch64 / sm_121a），CUDA 13.0，121.6GB 统一内存。
模型：0.8B 参数 Qwen3 系基座 VLM（GDN + full-attn 混合，tied embeddings）。

## 1. 数据准备

- 测试集：**500 张商品图，随机抽样自 Noah-Wukong 开源数据集**（wanng/wukong100m 公开中文图文语料，
  取 `wukong_train-00000-of-00032.parquet` 分片，seed 42）：

```bash
python scripts/prepare_images.py --parquet data/wukong_train-00000-of-00032.parquet \
  --outdir data/images --manifest data/manifest.jsonl --target 500 --max-candidates 1200 --seed 42
python scripts/cap_images.py data/manifest.jsonl   # 超官方 1280 视觉 token 预算的图等比缩放
```

- 陷阱：prepare_images 的 executor 要取消剩余 futures，否则多下载数倍图片；
  大图（>1280 视觉 token）会爆 8192 上下文，必须按官方预算缩放（29/500 张触发）

## 2. NVFP4 量化（ModelOpt）

```bash
docker run --rm --gpus all -v $WB:/wb -v $WB/venv-modelopt:/wm-opt \
  nvcr.io/nvidia/pytorch:25.11-py3 /wm-opt/bin/python scripts/nvfp4_quantize.py \
  --src /wb/models/<model> --images-dir /wb/data/images \
  --out /wb/models/<model>-NVFP4 --num-calib 128
```

- 校准 128 图，耗时 ~22s；ModelOpt 0.37 导出 API：`export_hf_checkpoint(model, dtype, export_dir)`
- 注意：导出层结构性跳过 lm_head（tie_word_embeddings 结构），生成的 checkpoint lm_head 仍为 BF16
  ——这是 lm_head WMMA 回退病理的来源（见 OPTIMIZATION.md §4）
- 免校准备选：官方 GPTQ-Int4 权重

## 3. vLLM 0.36.0 宿主部署（最终配置）

宿主缺 python3.12-dev（triton JIT 编译 driver.c 需要），从 pytorch 容器提取头文件：

```bash
docker run --rm -v $WB/deps:/out nvcr.io/nvidia/pytorch:25.11-py3 bash -c \
  "cp -r /usr/include/python3.12 /out/ && mkdir -p /out/aarch64-linux-gnu && \
   cp -r /usr/include/aarch64-linux-gnu/python3.12 /out/aarch64-linux-gnu/"
export CPATH=$WB/deps/python3.12:$WB/deps
export VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=$WB/fi_cache   # 持久 autotune 缓存，免重复 tune
```

**fa .so 移植（必须）**：0.36 wheel 的 flash_attn `.so` 含超驱动（580/CUDA13.0）支持范围的 PTX，
直接加载报 `cudaErrorUnsupportedPtxVersion`；从容器构建拷贝 abi3 稳定 ABI 的 `.so`：

```bash
docker run --rm --entrypoint bash \
  -v $WB/venv-vllm036/lib/python3.12/site-packages/vllm/vllm_flash_attn:/dest \
  vllm/vllm-openai:<digest> -c \
  "cp /usr/local/lib/python3.12/dist-packages/vllm/vllm_flash_attn/_vllm_fa{2,3}_C.abi3.so /dest/"
```

（abi3 ABI 跨 torch 2.13→2.14 加载成功，GB10 实测通过。）

**模型文件权限**：root 属主文件对宿主用户不可读，容器内 `chmod -R a+rX /models`。

**内存防护（serve 脚本内置，共存环境下必须）**：

| 防护 | 值 | 背景 |
|---|---|---|
| RAM 预检 | ≥40GB 才启动（`LC_ALL=C free`），启动期轮询 | 曾发生系统 OOM（见 OPTIMIZATION.md §6） |
| `--gpu-memory-utilization` | 0.15（原 0.30） | 与共存服务（~29GB）叠加时预留过大触发 OOM |
| KV cache | 3GB（原 6GB） | 同上 |
| `TORCHINDUCTOR_COMPILE_THREADS` | 2 | 限制 compile 期内存/进程峰值 |
| 并行启动 | 共存时禁止并行启动多个推理服务 | 同上 |

## 4. 启动与基准

```bash
bash scripts/serve_vllm036.sh 8100 nvfp4
# 等效 vllm 参数: --gpu-memory-utilization 0.15 --kv-cache-memory 3GB
#   --max-model-len 8192 --no-enable-prefix-caching --mm-processor-cache-gb 0
#   --reasoning-parser qwen3 --mm-processor-kwargs <vis512 预算>

bash scripts/run_suite.sh vllm036 nvfp4 8100 \
  '{"top_k":20,"min_p":0.0,"chat_template_kwargs":{"enable_thinking":false}}'
bash scripts/run_quality.sh vllm036-nvfp4-vis512 8100 \
  '{"top_k":20,"min_p":0.0,"chat_template_kwargs":{"enable_thinking":false}}' 40
```

- 基准客户端依赖：`huggingface_hub aiohttp pandas pyarrow pillow requests gguf`（工具 venv）
- 协议与 Ada 篇相同：三种到达模式（burst/staggered/poisson），warmup 丢弃，双缓存关闭
- poisson 到达间隔公式：`mean_ms = 1.25 × W_C / C`（80% 负载），不是 1250×
- GPU 门控：轮前等待共存服务空闲；轮内 2Hz 监测 util/时钟/功耗/共存进程 CPU
  （GB10 上 nvidia-smi 显存字段报 N/A，监测器需宽容解析；util 字段可靠）
- 报告聚合：对 `results/bench_*.json` 逐文件取 aggregate 段汇总（mean/p99/吞吐/成功率）

## 5. 其他引擎复现（对照用）

- **SGLang**：容器内建 venv（`--system-site-packages`）装 `sglang>=0.5.15` + `sgl-kernel`
  （镜像源有 aarch64 轮子）→ 补装被容器 system 包掩盖的宿主传递依赖（numpy/aiohttp/pyzmq 等，
  用 venv 内 `python -m pip`，venv pip 脚本 shebang 指向容器路径不可用）；
  启动需 `--disable-radix-cache`（否则 MM 缓存命中率 36-43% 延迟虚低）
- **llama.cpp**：必须用 GGUF 转换 revision 编译（本地新版构建与官方 GGUF 张量命名不兼容，
  缺 ssm_beta_alpha 融合张量支持）；源码经 GitHub 镜像拉取，CUDA sm_121a-real 编译
- **容器构建 vLLM**：官方 `vllm/vllm-openai` 镜像直接 serve（bf16/fp8/gptq/nvfp4 各权重）

## 6. 关键陷阱汇总（本平台踩过）

1. vLLM 默认开 prefix caching + MM 处理器缓存（命中率 36-43%）→ 重复图片延迟虚低，必须禁用
2. 0.36 wheel 的 flash_attn PTX 超驱动 → fa .so 从容器构建移植（§3）
3. serve 脚本 pkill 模式与真实 cmdline 不符 → 旧进程占端口假 READY；启动后校验进程唯一性
4. flashinfer autotune 大 shape（5266 tokens 批量 prefill）掉出 tuning bucket →
   回退未调优 tactic（"perf cliff"）；持久化 autotune 缓存 + 监控回退警告
5. 共存服务 OOM 叠加（§3 内存防护表）
6. toy kernel 选择检查纳入 profiling 第一步：sm_121 上 FP32 matmul 选中 cutlass_80_simt、
   BF16 skinny GEMM 选中 cutlass_80_wmma——平台 kernel 选择异常的最早线索
7. nsys：宿主真实二进制挂载进容器直接调用（wrapper 因版本检查拒绝，绕过即可）；
   ncu：需 privileged 容器（`RmProfilingAdminOnly=1`）；
   vLLM 在 docker 独立命名空间时宿主非 root 无法注入 → 用假设驱动调优实验替代定位瓶颈