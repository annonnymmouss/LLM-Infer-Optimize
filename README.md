# LLM-Infer-Optimize

小参数多模态模型 GPU 推理优化的实测记录，覆盖两个平台：**RTX 4090（Ada, sm_89）** 与
**DGX Spark 级（GB10, sm_121a, aarch64）**。全部数字来自受控基准测试（同协议 A/B、质量门、
噪声带校准；Ada 篇双机交叉复验 ±6.1% 以内），方法与负面结果同样收录。

## 工作负载

- **模型**: 0.8B 参数视觉语言模型（Qwen3 系 0.8B 基座，GDN + full-attn 混合架构）
- **任务**: 单图输入 → 中文描述生成（max_tokens=70，thinking off）
- **采样**: temperature 0.7 / top_p 0.8 / top_k 20 / presence_penalty 1.5
- **测试集**: 500 张商品图，**随机抽样自 Noah-Wukong 开源数据集**（wanng/wukong100m 公开中文图文语料，
  seed 42；其中 29 张超过官方 1280 视觉 token 预算的图已等比缩放至 ≤1,310,720 px²）；
  视觉 token 预算 = 像素面积 / 1024（1 视觉 token = 32×32 px，patch16 × merge2）
- **引擎**: vLLM 0.36.0（torch 2.14.0+cu130），max-model-len 8192，
  prefix cache 与 mm-processor cache 均关闭（避免缓存命中造成的延迟虚低）

## 头条数字

**RTX 4090（主测机，C16 burst 平均延迟）**：

| 阶段 | C16 burst mean | 吞吐 | 累计改善 |
|---|---|---|---|
| BF16 + 视觉预算 1280（基线） | 393.2 ms | 33.4 img/s | — |
| + GPTQ-Int4 + 视觉预算 384 + encoder cudagraph + FP8 lm_head + cuBLASLt workspace（kfinal） | 295.6 ms | 45.9 img/s | -24.8% |
| + 客户端预缩放 + lm_head 词表裁剪（combo-final） | 261.3 ms | 50.7 img/s | **-33.5%（吞吐 +48%）** |
| + FA2 num_splits=1 补丁 + 视觉预算 256（combo-final-v3） | 240.0 ms | 57.1 img/s | 饱和吞吐 **91.3 img/s** |

单并发延迟：127.3 ms（BF16 基线）→ **89.6 ms**（最终配置，-29.6%）。

**GB10（同模型同协议）**：C1 391→**220 ms**（-44%）；C16 burst 1073→**597 ms**
（-44%，吞吐 12.1→21.5 img/s，+77%；staggered 26.7 img/s）。
最终配置绝对性能：4090 为 GB10 的 2.2-2.4x（带宽差 ~3.7x 主导）。

## 仓库结构

```
├── README.md            # 本文件：入口
├── PLATFORM-DIFF.md     # 共享层：平台差异实锤、配方/方法可迁移性、跨平台终局
├── METHODOLOGY.md       # 共享层：测量方法学与陷阱清单（平台无关）
├── ada4090/             # RTX 4090（Ada, sm_89）篇
│   ├── OPTIMIZATION.md  #   方法全目录：24 项操作（10 采纳 + 14 否决/关闭）
│   ├── BENCHMARKS.md    #   客观数据表：引擎矩阵、预算轴、到达模式、质量评估
│   ├── REPRODUCE.md     #   复现步骤：环境、启动参数、补丁位置
│   └── scripts/         #   可执行资产：基准客户端、补丁重放、词表构建、质量评估
└── gb10/                # GB10（DGX Spark 级, sm_121a）篇
    ├── OPTIMIZATION.md  #   方法全目录：NVFP4 选型、lm_head WMMA 回退病理、工程事故
    ├── BENCHMARKS.md    #   客观数据表：引擎×量化矩阵、kernel 分解、微基准
    ├── REPRODUCE.md     #   复现步骤：fa .so 移植、内存防护、基准协议
    └── scripts/         #   可执行资产：数据准备、量化、启动、套件、门控/遥测
```

阅读路径：
- 快速了解 → 本页 + [PLATFORM-DIFF.md](PLATFORM-DIFF.md)（哪些经验可带走）
- 单平台深入 → 对应平台目录的 OPTIMIZATION.md（每项操作的机制与实测收益）
- 做类似测量 → [METHODOLOGY.md](METHODOLOGY.md)（A/B 有效性、profiling 伪影、噪声底线校准）

## 核心经验（三句话）

1. **小模型推理的瓶颈是分层的**：C1 是 kernel 延迟 + host 调度间隙（Ada：marlin GEMM 占 53.6%
   kernel 时间，host gap ~23%；GB10：lm_head 单 kernel 占 79%）；高并发饱和是 prefill 主导
   （Ada C128+ 时 70%+ 时间在 prefill，decode 聚合硬顶 ~2964 tok/s）。不同层要用不同的杠杆，
   用错层级的优化全部中性或负优化。
2. **视觉 token 预算是吞吐/质量权衡的主轴**（两平台共同的最大单点收益）：Ada 预算 1280→384→256→128，
   饱和吞吐 33→77→91→120 img/s，语义质量在 256 档进入噪声带（图文相似 -0.5%）；
   GB10 1280→512 即拿 -21.5%（C16b）。
3. **配方不可迁移，方法可迁移**：量化格式取舍、图捕获开关、kernel 选择健康度逐平台反转
   （FP8 权重在 GB10 -29% 有效、在 4090 噪声级；encoder cudagraph 一采纳一否决；
   WMMA 回退病理只存在于 GB10 容器栈）；而预算轴分析、lm_head 中心化定位、测量纪律
   （同机交错 A/B、噪声带校准、缓存禁用协议）两平台全部复用且命中。