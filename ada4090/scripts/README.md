# ada4090/scripts — 可执行资产索引

约定：
- `$WB` = 工作目录根（含 models/ data/ scripts/ results/ venv/），脚本内以
  `WB=/path/to/workbench`（shell）或 `os.environ.get("WB", ...)`（python）占位，
  使用前替换/导出；
- `MDIR` = `$WB/models/` 下的模型目录名；
- 模型名一律以占位符出现（文档 `<model>` / shell `$MDIR`），served-model-name 统一 `target`。

## 文件索引

### 基准与监控
| 文件 | 用途 |
|---|---|
| `bench_client.py` | 基准客户端：burst / staggered / poisson / poisson_flush / poisson_paced 五种到达模式；图片 base64 预载；输出逐请求 + 聚合 JSON（mean/p50/p90/p95/p99/吞吐/成功率）；`--save-texts` 供质量评估 |
| `gpu_gate.py` | 轮前 GPU 门控：util 连续 N 次超阈值判忙，超时退出（调用方标记 skip）；`--gpu N` 多卡隔离 |
| `gpu_monitor.py` | 轮内 ~2Hz 遥测（util/显存时钟/SM 时钟/功耗/温度）→ JSONL，事后与轮次时间窗对齐分析 |

### 服务启动
| 文件 | 用途 |
|---|---|
| `serve_vllm.sh` | vLLM 0.36.0 启动（bf16/fp8/gptq × default/vis512 × GPU 选择）；含内存防护与假 READY 防护（pkill 模式 + 健康检查）；最终配置的环境变量见 ../REPRODUCE.md §3 |

### 补丁重放（vllm 重装后需重放；幂等，支持 --revert）
| 文件 | 用途 |
|---|---|
| `apply_lmhead_fp8.py` | FP8 lm_head + 词表裁剪运行时补丁（logits_processor.py 三个 hunk，锚点为 vllm 0.36.0 原版）；运行时开关 `VLLM_LMHEAD_FP8=1` / `VLLM_LMHEAD_PRUNE=<vocab.json>` |
| `apply_ns1.py` | FA2 num_splits=1 补丁（flash_attn_interface.py，禁 split-KV+combine） |
| `test_fp8_head.py` | FP8 head 离线正确性测试（合成权重 rel_L2 + argmax 一致性） |

### 数据与质量
| 文件 | 用途 |
|---|---|
| `prescale_budgets.py <budget> [...]` | 客户端预缩放生成：cv2 bilinear + smart_resize（factor=32、面积预算、f32 舍入对齐服务端语义）→ `data/images<N>/` |
| `build_v3.py` | lm_head 词表 v3 构建：观测并集 ∪ 覆盖审计集外 ∪ 公开中文图文语料 BPE 词表（`WUKONG_PARQUET` 指定语料分片）；含覆盖率假设检验输出 |
| `coverage_audit.py` | 词表覆盖审计：未裁剪 head 生成 → 重分词 → 集外 id/位置率/caption 率 + top 集外 token；`--growth` 输出 type-token 曲线（未饱和区外推仅作量级参考） |
| `eval_embedding_quality_500.py` | 500 图配对 embedding 质量评估（Qwen3-VL-Embedding-2B，float32 累加——bf16 会塌缩 4 位小数差异） |
| `compare_quality.py` | bigram 阶梯对比（vs 参考档 + 参考档重跑噪声带） |
| `bench_lmhead_4090.py` | lm_head GEMM 微基准（BF16 vs FP8 `_scaled_mm`，对访存地板） |

## 典型流程

```bash
# 0. 补丁重放（vllm 重装后）
python ada4090/scripts/apply_lmhead_fp8.py $WB
python ada4090/scripts/apply_ns1.py $WB

# 1. 启动（最终配置环境变量见 ../REPRODUCE.md §3）
bash ada4090/scripts/serve_vllm.sh 8100 gptq 1 vis256

# 2. 基准
python $WB/scripts/bench_client.py --base-url http://localhost:8100 --model target \
  --images-dir $WB/data/images256 --concurrency 16 --pattern burst \
  --rounds 1 --warmup 10 --limit 500 --extra-json '<sampling json>' \
  --output $WB/results/exp_<tag>.json

# 3. 质量（可选）
python $WB/scripts/compare_quality.py ...          # bigram 阶梯
python $WB/scripts/eval_embedding_quality_500.py  # embedding 配对
```