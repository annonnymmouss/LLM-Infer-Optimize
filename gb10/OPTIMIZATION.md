# GB10 平台优化方法全目录（机制 → 实测效果 → 状态）

与 Ada/4090 篇同模型、同协议、同测试集（Noah-Wukong 开源数据集抽样 500 张商品图）的跨平台记录。
本文收录：引擎/量化选型、本平台最大的单点发现（lm_head WMMA 回退病理）、引擎版本杠杆、
被否决的操作、工程事故与防护。负面结果与正面结果同等收录。

## 0. 汇总表

| # | 操作 | 层级 | 实测效果 | 状态 |
|---|---|---|---|---|
| 1 | NVFP4 权重量化（ModelOpt 校准 128 图，22s） | 模型 | C1 -38% / C16b -19%（vs bf16） | 采纳（本平台胜出格式） |
| 2 | 视觉 token 预算 1280→512 | 视觉 | C16b -21.5% / C16s -16.4%，质量无损 | 采纳 |
| 3 | 引擎升级：容器构建 → vLLM 0.36.0 | 引擎 | 同配方 C1 -10.5% / C16b -18.5% / C16s -20.4% | 采纳 |
| 4 | FP8 权重量化 | 模型 | C1 -29%（391→279） | 备选（NVFP4 更优） |
| 5 | KV cache fp8 | serving | 无收益 | 否决 |
| 6 | max-num-batched-tokens 16384 | serving | 无收益 | 否决 |
| 7 | max-num-batched-tokens 4096（bucket miss 规避） | serving | C16 +1.6~1.8% 略差，警告反增 | 否决 |
| 8 | encoder cudagraph（`cudagraph_mm_encoder`） | 视觉 | C1 -4% 但 C16 +12% 恶化 | 否决（与 4090 相反） |
| 9 | lm_head NVFP4 量化移植（checkpoint 手术） | kernel | 格式验证通过，引擎加载死路 | 关闭（留档） |
| 10 | lm_head triton monkey-patch | kernel | 收益 ≤2.7%（已达访存地板） | 否决 |
| 11 | GPTQ-Int4（免校准备选） | 模型 | C1 -35%（253 vs 391），劣于 NVFP4 | 备选 |

## 1. 平台画像与约束

- **硬件**: NVIDIA GB10（DGX Spark 级），aarch64 / sm_121a，121.6GB 统一内存，
  内存带宽 **273 GB/s**（规格；微基准实测有效 ~233 GB/s，达成率 85%），CUDA 13.0
- **与 4090 的本质差异**: 统一内存容量大一个数量级（121.6GB vs 24GB 显存），但带宽差 ~3.7x
  （273 GB/s vs 1008 GB/s 规格 / ~940 GB/s 实测有效）→ 访存主导的小模型推理天然吃亏；
  容量优势在本场景（0.8B 模型）换不成吞吐
- **共存环境**: 同机常驻一个 35B 级推理服务（~29GB 占用）→ 所有测量经 GPU 门控 + 轮内 2Hz 监测
  （实测全部轮次争抢 = 0s，无污染）；并引发一次系统级 OOM 事故（见 §6）
- **profiling 基建**: nsys 用宿主真实二进制挂载进容器绕过 wrapper 版本检查；
  ncu 需 privileged 容器（`RmProfilingAdminOnly=1`）；vLLM 跑在 docker 独立命名空间时
  宿主非 root 无法注入 → 部分阶段改用"假设驱动调优实验"定位瓶颈（视觉预算实验命中 +21%）

## 2. 引擎与量化格式选型

结论先行：**NVFP4 是本平台胜出格式**（Blackwell 原生；sm_89 不支持——格式绑定平台，见 ../PLATFORM-DIFF.md）。

- **NVFP4**（ModelOpt 校准生成，128 图 / 22s）：C1 391→244、C16b 1073→904；叠加视觉预算后
  C16b 733（容器构建）→ 597（0.36 栈）
- **FP8 权重**：C1 391→279（-29%）、C16b 1073→968——**与 4090 上"FP8 权重无优势（-0.8% 噪声级）"
  结论相反**。同一操作两平台一正一无效，量化格式取舍必须逐平台实测
- **GPTQ-Int4**：C1 253（-35%），免校准备选，全面劣于 NVFP4
- **llama.cpp q4_k_m**：单流有竞争力（C1 305ms）但 C≥4 急剧劣化（C16b 2438ms = vLLM 的 3.3x），
  仅适合边缘/单流场景
- **SGLang bf16**：单流优秀（C1 342ms），并发档与 vLLM bf16 相当
- **Transformers 裸跑**（参考基线）：C1 912ms（vLLM bf16 的 2.3x 慢）；C16 = 36.3s
  （朴素线程池无服务端批处理，CUDA stream 串行化）

## 3. 视觉 token 预算 1280→512

机制与 4090 篇相同：prefill 计算量随视觉 token 数线性增长；C1 decode 主导时无感，
C16+ prefill 争抢主导时收益显著。像素面积预算 1,310,720 → 524,288，prefill 计算量降 ~40%。

效果：C16b **-21.5%** / C16s **-16.4%**，C1 无感（244→241，decode 主导）。
质量：40 图人工抽检，品类/颜色/材质/品牌文字与 BF16 基准语义一致。
该平台只验证到 512 档（更低档未测）；4090 篇验证到 128 档并定位了质量噪声带。

## 4. lm_head WMMA 回退病理（本平台最大发现）

**现象**（nsys 离线 trace，NVFP4+vis512，C1 相位 30 请求）：
**79% 的 GPU kernel 时间（3.6s/4.5s）集中在单一 kernel**：
`cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x1_tn_align8`，
825 次调用 × 平均 4.4ms；grid (8,970)×32 tile = 248,320 = **vocab_size 精确匹配**。

**根因链**：
1. cuBLASLt 在 sm_121 上为 BF16 skinny GEMM 选了 **sm_80 WMMA 回退 kernel**
   （同一环境的 toy FP32 matmul 也选中 cutlass_80_simt——平台 kernel 选择异常的第一个线索）；
2. 该 GEMM 的身份 = **lm_head logits**（M≈1 decode × N=248320 × K=1024，BF16）；
3. 为什么是 BF16：tie_word_embeddings=True → NVFP4 量化默认 ignore lm_head →
   508MB/step 的 BF16 权重流量（273GB/s 下地板 1.86ms，实测 4.4ms = 2.4x 地板）；
4. 影响：~27.5 decode steps × 4.4ms ≈ 120ms/请求 = C1 e2e（246ms）的 **~49%**。

**微基准**（M∈{1,16,600} × N=248320 × K=1024）：
BF16 M=1 = 2.18ms（地板 1.86ms 的 1.17x；有效带宽 ~233GB/s = 规格 85%）vs
FP8 `_scaled_mm` = 1.16ms → **1.88x**；持续 600 iter 无降频（时钟恒 2099MHz、功耗 17.8W）
→ 排除时钟因素。

**serving 中 4.4ms vs 独立 2.18ms 的 2x 环境放大**（trace p50=4692µs，系统性 2.1x 非离群值）：
排查结论 = **容器构建栈特有**（torch 2.13/旧版 cuBLAS）；0.36 栈下同 kernel 同 grid
avg 2168µs = 独立基准 2180µs = 地板×1.17 → **引擎升级即解决**，无需手术。

**lm_head 量化手术尝试（死路，但过程留档）**：
- modelopt 导出层结构性跳过 lm_head（无条件 `exclude_modules += lm_head`；
  NVFP4_DEFAULT_CFG 内置 `*lm_head*: {enable: False}` 模块级禁用条目，
  设 `enable:True` 触发 pydantic 校验错——**正确修复 = 删除该禁用条目**，
  让 quantizer 落入启用模式）；
- 移植脚本 + 格式交叉验证成功（lm_head roundtrip rel-L2 9.47%，重写 checkpoint 1185 张量）；
- **阻塞点**: 两个 vLLM 版本均无法加载——ParallelLMHead 基于 VocabParallelEmbedding，
  `create_weights` 不走量化路径，参数结构固定 BF16，与 packed U8 [248320,512] shape 不匹配
  （报错 `no module or parameter named 'lm_head.input_scale'`）；
- 决策：lm_head 量化路线搁置（checkpoint 保留备查）。0.36 已使该 kernel 贴近访存地板
  （~2.17ms × 27.5 步 ≈ 60ms / 220ms e2e ≈ 27%）。

**收尾判据**（防止无限深挖）：C1 相位 lm_head 占 kernel busy 78% 但已达地板；
剩余线索全部低 ROI——triton monkey-patch ≤2.7%、C1 非 kernel 开销（~35-40% e2e）属调度深水区、
C16 的 "other 37%" 分散无单点 → **停止深挖**。
**跨平台对照：此病理在 sm_89 上不存在**（4090 上 cutlass_80_wmma 仅占 C16 kernel 时间 3.2%）——
平台 kernel 选择异常真实存在，且只能靠实测发现（toy kernel 选择检查应纳入 profiling 第一步）。

## 5. 引擎版本是独立杠杆

同一 NVFP4+vis512 配方，容器构建（2026-10 dev）→ vLLM 0.36.0 宿主部署，全量套件：
**C1 -10.5% / C4b -14.1% / C16b -18.5% / C16s -20.4% / C16p -18.4%**（7000/7000 成功）。

机制：0.36 栈的 cuBLAS/kernel 选择不同——lm_head WMMA kernel 跑满速（2.17ms ≈ 地板×1.17，
容器栈同 kernel 4.4ms）；prefill logits（大 M）改用 **nvjet_sm121 原生 kernel**；
GDN 用 flashinfer sm120 FullyFusedD kernel。
**启示：引擎升级本身就是免费的 kernel 级优化，值得在每次大版本升级后重跑全套基线。**

宿主部署修复链（升级的隐性成本，详见 REPRODUCE.md）：
PTX 工具链错误（fa .so 移植）→ 编码器 attention 后端 → serve 脚本假 READY → 内存防护。

## 6. 工程事故与防护（GB10 特有）

| 事故/陷阱 | 现象 | 防护/解法 |
|---|---|---|
| **系统 OOM** | 引擎启动（compile + JIT workers + util 0.30 预留 36GB）与共存服务（29GB）叠加 → 整机 OOM，共存服务/tmux/会话全被杀 | RAM 预检 ≥40GB 才启动；util 0.30→0.15；KV 6→3GB；`TORCHINDUCTOR_COMPILE_THREADS=2`；启动期轮询 RAM；共存时禁止并行启动多个推理服务 |
| **PTX 工具链错误** | 0.36 wheel 的 flash_attn .so 含超驱动（580/CUDA13.0）支持范围的 PTX → `cudaErrorUnsupportedPtxVersion` | 从容器构建拷贝 `_vllm_fa2/fa3_C.abi3.so`（abi3 稳定 ABI，跨 torch 2.13→2.14 加载成功） |
| **假 READY** | serve 脚本 pkill 模式与实际 cmdline 不符 → 旧进程占端口，健康检查误报就绪 | pkill 模式必须匹配真实 cmdline；启动后校验进程唯一性 |
| **flashinfer autotune 性能悬崖** | 大 shape fp4_gemm（5266 tokens 批量 prefill）掉出 tuning bucket → 回退未调优 tactic（框架明示 "perf cliff"） | 持久化 autotune 缓存目录（免重复 tune）；大 shape 监控回退警告 |
| **模型文件权限** | root 属主文件对宿主用户不可读 | 容器内 `chmod a+rX` |
| **toy 测试暴露平台异常** | sm_121 上 FP32 matmul 选中 cutlass_80_simt | 把 toy kernel 选择检查纳入 profiling 第一步（本次病理的最早线索） |
| **nvidia-smi 字段缺失** | GB10 上显存字段报 N/A | 监测器需宽容解析 N/A；util 字段可靠 |

## 7. 最终配置与累计效果

**配置**: vLLM 0.36.0 + NVFP4 + vis512 + encoder CG **off** + 默认 max-num-batched-tokens。

| 指标 | bf16 基线 | +NVFP4+vis512（容器） | **+0.36（最终）** | 累计 |
|---|---|---|---|---|
| C1 mean | 391ms | 246ms | **220ms**（p99 374） | **-44%** |
| C4b mean | 507ms | 339ms | **291ms** | -43% |
| C16b mean | 1073ms | 733ms | **597ms @ 21.5 img/s**（p99 784） | **-44%（吞吐 +77%）** |
| C16s mean | 1089ms | 743ms | **591ms @ 26.7 img/s** | -46% |
| C16p mean | 842ms | 547ms | **446ms @ 20.2 img/s** | -47% |

质量门（40 图人工抽检）：与 BF16 基准语义一致（品类/颜色/材质正确，品牌文字轻微简写）；
NVFP4+vis512 平均 57.9 字 vs 基线 53.7 字。

并发模式选择（最终配置数据）：追吞吐用 staggered C16（26.7 img/s，流水线不断流）；
追 p99 稳定用 burst 调度（p99 784 vs staggered 1070，波次内批量 prefill 效率高）；
真实随机流量 poisson 80% 负载延迟最低（446ms）。