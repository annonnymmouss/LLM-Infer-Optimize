# gb10/scripts — 可执行资产索引

约定：
- `$WB` = 工作目录根（含 models/ data/ scripts/ results/ venv/），脚本内以
  `WB=/path/to/workbench` 占位，使用前替换；
- `MDIR` = `$WB/models/` 下的模型目录名；served-model-name 统一 `target`；
- `TORCH_WHEEL` / `PIP_INDEX` / `GH_PROXY` 为外部 URL 占位（镜像/直连按网络环境设定）。

## 文件索引

### 数据准备
| 文件 | 用途 |
|---|---|
| `prepare_images.py` | 从 Wukong parquet 分片筛选/抽样/下载图片：`--url-filter` 正则可配（原始运行用 CDN 域名正则锁定商品图托管域；默认接受任意 URL）；固定 seed、并发下载、PIL 校验、EXIF/alpha 预处理 |
| `cap_images.py` | 视觉 token 预算封顶：像素面积超官方 1280 预算的图等比缩放（LANCZOS，JPEG q88），manifest 同步更新 |

### 量化
| 文件 | 用途 |
|---|---|
| `nvfp4_quantize.py` | ModelOpt NVFP4 量化（128 图校准，~22s；容器内运行） |
| `nvfp4_quantize_untie.py` | lm_head 解绑 + 量化实验版（tie_word_embeddings 病理研究用；产物加载死路见 ../OPTIMIZATION.md §4，留档） |
| `transplant_lmhead_nvfp4.py` | lm_head NVFP4 checkpoint 移植手术（独立打包 + roundtrip 交叉验证 + checkpoint 重写；因 ParallelLMHead 结构限制引擎无法加载——死路留档） |

### 环境与启动
| 文件 | 用途 |
|---|---|
| `install_vllm036.sh` | 宿主 venv 构建：torch 2.14+cu130 aarch64（`$TORCH_WHEEL` 直装）+ vllm 0.36.0 --no-deps + 逐包依赖（skip-on-failure）+ 导入验证。fa .so 移植与 CPATH 见 ../REPRODUCE.md §3 |
| `serve_vllm036.sh` | 启动（nvfp4/nvfp4-untie/bf16）；内置 OOM 防护：RAM 预检 ≥40GB、util 0.15、KV 3GB、编译线程=2、共存服务冲突提示 |
| `serve_sglang.sh` | SGLang 对照启动（`--disable-radix-cache` 必开，否则 MM 缓存命中延迟虚低） |
| `serve_llama.sh` | llama.cpp 对照启动（需 pinned revision 构建，见 build_llama_pinned.sh） |
| `build_llama_pinned.sh` | llama.cpp 按 GGUF 转换时的精确 revision 编译（sm_121a-real；张量命名兼容性校验 ssm_beta_alpha） |

### 基准与质量
| 文件 | 用途 |
|---|---|
| `run_suite.sh` | 单引擎配置全套件：C1 burst + C4/C16 × {burst, staggered, poisson} 共 7 子跑（已存在结果自动跳过） |
| `run_round.sh` | 单子跑：GPU 门控 → 遥测启动 → bench_client → 结果 JSON（门控超时写 skip 标记） |
| `run_quality.sh` | 质量跑：固定 40 图子集 C1，`--save-texts` |
| `gpu_gate.py` / `gpu_monitor.py` | 门控/遥测（通用化变体：共存服务 CPU 跟踪已移除，争抢经 util/时钟异常事后识别） |

## 典型流程

```bash
export WB=/path/to/workbench TORCH_WHEEL=<torch wheel url>
bash gb10/scripts/install_vllm036.sh
# fa .so 移植 + CPATH：见 ../REPRODUCE.md §3（一次性）

bash gb10/scripts/serve_vllm036.sh 8100 nvfp4
bash gb10/scripts/run_suite.sh vllm036 nvfp4 8100 '<sampling json>'
bash gb10/scripts/run_quality.sh vllm036-nvfp4-vis512 8100 '<sampling json>' 40
```