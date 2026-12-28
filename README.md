# LLM-Infer-Optimize-Ada

RTX 4090 (Ada, sm_89) 上小参数多模态模型推理优化的实验记录：每一项优化操作的机制、实测收益与适用条件。
全部数字来自受控基准测试（两台独立 RTX 4090 机器交叉复验，差异 ±6.1% 以内），方法与负面结果同样收录。

## 工作负载

- **模型**: 0.8B 参数视觉语言模型（Qwen3 系 0.8B 基座，GDN + full-attn 混合架构），GPTQ-Int4 量化变体
- **任务**: 单图输入 → 中文描述生成（max_tokens=70，thinking off）
- **采样**: temperature 0.7 / top_p 0.8 / top_k 20 / presence_penalty 1.5
- **测试集**: 500 张商品图，**随机抽样自 Noah-Wukong 开源数据集**（wanng/wukong100m 公开中文图文语料，
  seed 42；其中 29 张超过官方 1280 视觉 token 预算的图已等比缩放至 ≤1,310,720 px²）；
  视觉 token 预算 = 像素面积 / 1024（1 视觉 token = 32×32 px，patch16 × merge2）
- **引擎**: vLLM 0.36.0（torch 2.14.0+cu130），gpu-memory-utilization 0.30，max-model-len 8192，
  prefix cache 与 mm-processor cache 均关闭（避免缓存命中造成的延迟虚低）

## 头条数字（主测机，C16 burst 平均延迟）

| 阶段 | C16 burst mean | 吞吐 | 累计改善 |
|---|---|---|---|
| BF16 + 视觉预算 1280（基线） | 393.2 ms | 33.4 img/s | — |
| + GPTQ-Int4 + 视觉预算 384 + encoder cudagraph + FP8 lm_head + cuBLASLt workspace（kfinal） | 295.6 ms | 45.9 img/s | -24.8% |
| + 客户端预缩放 + lm_head 词表裁剪（combo-final） | 261.3 ms | 50.7 img/s | **-33.5%（吞吐 +48%）** |
| + FA2 num_splits=1 补丁 + 视觉预算 256（combo-final-v3） | 240.0 ms | 57.1 img/s | 饱和吞吐 **91.3 img/s** |

单并发延迟：127.3 ms（BF16 基线）→ **89.6 ms**（最终配置，-29.6%）。

## 文件索引

| 文件 | 内容 |
|---|---|
| [OPTIMIZATION.md](OPTIMIZATION.md) | **方法全目录**：每项操作的机制、实测收益/损失、采纳状态（含 14 项被否决的负面结果） |
| [BENCHMARKS.md](BENCHMARKS.md) | 客观数据表：引擎矩阵、延迟分位数、预算扫描、到达模式敏感性、GPU 利用率、质量评估 |
| [METHODOLOGY.md](METHODOLOGY.md) | 测量方法学与陷阱清单：A/B 有效性、profiling 伪影、质量评估设计、噪声底线校准 |
| [REPRODUCE.md](REPRODUCE.md) | 复现步骤：环境、启动参数、基准协议、补丁位置 |

## 核心经验（三句话）

1. **小模型推理的瓶颈是分层的**：C1 是 kernel 延迟 + host 调度间隙（marlin GEMM 占 53.6% kernel 时间，
   host gap ~23%）；高并发饱和是 prefill 主导（C128+ 时 70%+ 时间在 prefill，decode 聚合硬顶 ~2964 tok/s）。
   不同层要用不同的杠杆，用错层级的优化全部中性或负优化。
2. **视觉 token 预算是吞吐/质量权衡的主轴**：预算 1280→384→256→128，饱和吞吐 33→77→91→120 img/s，
   语义质量在 256 档进入噪声带（图文相似 -0.5%），继续降预算才出现可测损失。
3. **到达模式决定尾延**：同一台机器，波次同步负载与标准闭环并发负载下，同并发的 p99 相差约 2 倍——
   差异来自 continuous batching 的 prefill/decode 混排干扰，是结构性属性，引擎配置旋钮（实测 3 族）均不可消除。
