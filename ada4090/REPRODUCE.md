# 复现步骤

占位约定：`$WB` = 工作目录根（含 models/ data/ scripts/ results/ venv/）。
本文引用的可执行资产随仓库收录于 `ada4090/scripts/`（索引见其 README.md）；
下文命令中 `scripts/` 即 `$WB` 下的脚本目录——从仓库复制过去或软链均可。

## 1. 环境

- Python 3.12，vLLM 0.36.0，torch 2.14.0+cu130，transformers 5.27.1，flashinfer 0.7.6（sm89）
- GPU：RTX 4090（sm_89），驱动/CUDA 13.x
- 模型：0.8B 参数 Qwen3 系基座 VLM（GDN + full-attn 混合，tied embeddings），GPTQ-Int4 变体

## 2. 数据准备

- 测试集：500 张商品图，随机抽样自 Noah-Wukong 开源数据集（wanng/wukong100m 分片，seed 42；
  29 张超过 1280 视觉 token 预算的图等比缩放至 ≤1,310,720 px²）+ manifest（idx/url/w/h）
- 视觉预算目录：按 token 预算预缩放（`prescale_budgets.py <N>`）——
  cv2 bilinear + smart_resize(factor=32, 面积预算 N×1024 px, f32 舍入对齐服务端语义)，
  生成 `data/images<N>/`；客户端预缩放使服务端零预处理（C16b -11.6%~-12.8%）
- 词表文件：`lmhead_prune_vocab_v3.json` = {ids, n_total, sources, note}，
  构成 = 观测并集 ∪ 覆盖审计集外 ∪ 公开中文图文语料 BPE 词表（构建脚本见 §6）

## 3. 服务启动（最终配置）

```bash
export CUBLASLT_WORKSPACE_SIZE=33554432        # 32MiB; 64MiB 反效果
export VLLM_LMHEAD_FP8=1                        # FP8 lm_head 运行时补丁
export VLLM_LMHEAD_PRUNE=$WB/results/lmhead_prune_vocab_v3.json
python -m vllm.entrypoints.openai.api_server \
  --model $WB/models/<model>-GPTQ --served-model-name target \
  --gpu-memory-utilization 0.30 --max-model-len 8192 \
  --no-enable-prefix-caching --mm-processor-cache-gb 0 \
  --reasoning-parser qwen3 \
  --compilation-config '{"cudagraph_mm_encoder":true}' \
  --host 0.0.0.0 --port 8100
```

注意：`--max-num-batched-tokens` 保持默认（1024）——512/2048 实测中性；
`--async-scheduling`、ngram 投机、KV-fp8、inductor 编译 ViT 均实测负优化，勿开。

## 4. 基准协议

```bash
python scripts/bench_client.py --base-url http://localhost:8100 --model target \
  --images-dir $WB/data/images256 --concurrency <C> \
  --pattern <burst|staggered|poisson|poisson_flush|poisson_paced> \
  --rounds 1 --warmup 10 --limit 500 \
  --extra-json '{"top_k":20,"min_p":0.0,"chat_template_kwargs":{"enable_thinking":false}}' \
  --output results/exp_<tag>.json
```

- max_tokens=70, temperature=0.7, top_p=0.8, presence_penalty=1.5（客户端默认）
- 图片启动时 base64 预载（客户端编码不计入时延）
- poisson：`--arrival-ms <1000/λ>`；poisson_paced：`--pace-k <K> --pace-ms 100`
  （K 必须 ≥ λ×平均服务时延 + 裕量，否则缓冲线性增长）
- 质量跑加 `--save-texts`；GPU util 采样：nvidia-smi ~4-5Hz 循环 + 时间窗记录，
  分析去头 25% 预热段

## 5. 运行时补丁（vllm 重装后需重放）

| 文件 | 内容 | 验证标记 |
|---|---|---|
| `vllm/model_executor/layers/logits_processor.py` | FP8 lm_head（RowWise `_scaled_mm`，tied 权重只读量化）+ 词表裁剪（行切片→FP8→scatter 回全词表零张量，集外 logits=0） | grep 标记字符串 |
| `vllm/vllm_flash_attn/flash_attn_interface.py` | FA2 num_splits=1（禁 split-KV+combine） | `grep -c VLLM_NS1_PATCH` = 1 |

补丁以确定性脚本重放（幂等，支持 --revert）：`scripts/apply_lmhead_fp8.py <venv>`
（logits_processor.py 三 hunk，锚点为 vllm 0.36.0 原版）与 `scripts/apply_ns1.py <venv>`
（flash_attn_interface.py）；队列脚本内启动前 grep 验证标记存在。
已知边界：集外 logits=0 的设计在"集内正 logits < top_k 个数"的极端分布下存在采样到
集外 token 的理论尾风险，可改 -inf 掩码消除（一行）。

## 6. 质量与审计脚本

以下脚本均收录于 `scripts/`（见其 README.md）：

- `eval_embedding_quality_500.py`：500 图配对 embedding 评估——
  Qwen3-VL-Embedding-2B（last-token pooling + L2），**float32 累加**（bf16 会塌缩 4 位小数差异），
  输出图文相似 mean/p10/min + 文文漂移 + 跨图 sanity
- `compare_quality.py`：bigram 阶梯（vs 参考档 + 参考档重跑噪声带）；**同机**独立重跑校准底线
  （temp 0.7 底线 ≈ bigram 0.52 / identical 24%，跨机对比无效）
- `coverage_audit.py`：覆盖审计（lm_head）——未裁剪 head 生成 → 重分词 → 集外 id/位置率/caption 率；
  语料覆盖 = 语料 BPE 词表 ∩ 集外 id
- `build_v3.py`：词表构建——观测并集（N 条生成）∪ 审计集外 ∪ 领域语料词表；
  领域语料可用公开中文图文数据集文本分片（315 万行级 → ~70k BPE id）；
  速度对词表大小中性（5k/71k/全词表同档），覆盖最大化无代价

## 7. 验证清单（每次配置变更后）

1. 补丁标记 grep（§5）
2. 健康检查 + 成功率（全量 100%）
3. 质量门槛：100 图 bigram vs 参考 + 人工抽检核心属性（品类/颜色/材质/规格/品牌字）
4. 延迟/吞吐：C1b + C16b + C128b 三档，对照历史带（±6%）
5. 同机交错 A/B 才用于收益判定（跨时段读数作废）
