# 优化方法全目录（机制 → 实测收益 → 状态）

所有收益均为受控 A/B 实测（同机、同协议、同质量门），负面结果（被否决的操作）同样收录——
避免重复踩坑的价值不低于正面结果。收益记法：延迟下降为负（好），上升为正（坏）。

## 0. 汇总表

| # | 操作 | 层级 | 实测收益 | 状态 |
|---|---|---|---|---|
| 1 | 视觉 token 预算 1280→384 | 视觉 | C16b -24.1% / C16s -21.3% | 采纳 |
| 2 | 视觉预算 384→256 | 视觉 | 饱和吞吐 76.8→91.3 img/s（+19%），质量≈噪声带 | 采纳 |
| 3 | 客户端预缩放（resize 移出服务端） | 视觉 | C16b -11.6%~-12.8% | 采纳 |
| 4 | encoder cudagraph（`cudagraph_mm_encoder`） | 视觉 | C1 -5.7% / C16s -7.4% | 采纳 |
| 5 | GPTQ-Int4 权重量化 | 模型 | C1 -5.0%，kernel busy -15%；C16 略负 +1.5% | 采纳（与预算叠加后全档胜） |
| 6 | FP8 lm_head 运行时补丁 | kernel | 微基准 1.85-1.96x；全量 C1 -2.0% / C16b -2.8% | 采纳 |
| 7 | CUBLASLT_WORKSPACE_SIZE=32MiB | kernel | C16s -7.2%（筛选）；64MiB 反效果 +2~4% | 采纳（32MiB） |
| 8 | lm_head 词表裁剪 v2（151,936→5,168） | kernel | C16b -3.7%；C1 中性 | 采纳（后被 v3 取代） |
| 9 | 词表 v3 领域语料增强（→71,104） | kernel | 集外需求 3.0%→0.064%；速度中性；质量=噪声底线 | 采纳 |
| 10 | FA2 num_splits=1 补丁 | kernel | C1 -1.7%（同机交错 A/B）；C16/C128 中性 | 采纳 |
| 11 | 异步调度 `--async-scheduling` | serving | 全档 +6~20% | **否决** |
| 12 | ngram 投机解码 | serving | 全档 +20.8~26.9% | **否决** |
| 13 | KV cache FP8 | serving | +0.9~4.9% | **否决** |
| 14 | inductor 编译 ViT（`compile_mm_encoder`） | 视觉 | 全档 +1.9~17.2% | **否决** |
| 15 | 运行时 FP8 ViT 补丁 | 视觉 | batch +9~14% | **否决** |
| 16 | TensorRT ViT 引擎（探针） | 视觉 | 单图 4.37x（15.29→3.50ms）；集成 ROI 低 | 关闭（数据留档） |
| 17 | max-num-batched-tokens 512/1024/2048 | serving | 三档全中性（尾延差异 < 噪声） | 关闭（中性） |
| 18 | 调度旋钮（mnbt 2048/8192/16384、gpu-mem-util 0.7） | serving | 全灭或中性 | **否决** |
| 19 | breakable cudagraph OFF | serving | C1 +23.5% | **否决** |
| 20 | 网关微批窗口（poisson + 固定窗口 flush） | 客户端 | 全档 FAIL 边缘，低负载反劣化 +43~49ms | **否决** |
| 21 | 限流准入（paced，在飞 ≤K 波次释放） | 客户端 | 高负载 p99 回收 100-300ms；不改变容量前沿 | 留档（有效但有限） |
| 22 | Triton 自研 int4 GEMV 原型 | kernel | o 投影 3.71us 胜 / gate_up、down 输 | 关闭（混合结果） |
| 23 | encoder cudagraph 预算扫描 | 视觉 | C256b +2.3%（噪声边缘）/ C16b -1.1% | **否决** |
| 24 | FP8 整模型权重（非 lm_head） | 模型 | C1 -0.8%（126 vs 127）；C16 +3.4% | **否决**（Ada 上无优势） |

## 1. 视觉路径（吞吐主轴）

### 1.1 视觉 token 预算

机制：prefill 计算量随视觉 token 数线性增长；C1 decode 主导时无感，C16+ prefill 争抢主导时收益显著。
1 视觉 token = 32×32 px（patch16 × merge2），预算 = 像素面积 / 1024。

| 预算 | 对应像素 | 饱和吞吐 (img/s) | 图文语义相似 vs 原图基线 | bigram vs 参考档（噪声带 0.345） |
|---|---|---|---|---|
| 1280（基线） | ~1130×1130 | 33.4 | 基准 | — |
| 384 tok（627×627） | 393K px | 76.8-78.0 | 基准档 | —（重跑噪声带 0.345） |
| **256 tok（512×512）** | 262K px | **91.3** | **-0.5% ≈ 无损** | **0.336 ≈ 噪声带** |
| 144 tok（384×384） | 147K px | 115.6 | -2.4% | 0.298（可测损失） |
| 128 tok（362×362） | 131K px | 120.0 | -3.1% | 0.285（抽检见主体偏移） |
| 原生 800px | 640K px | ~35（C8b 档） | 基准 | — |
| 原生 3000px | 8854 tok | 1.68 | — | —（30x 暴跌，排除大图路线） |

质量评估方法见 ../METHODOLOGY.md（bigram 阶梯 + Qwen3-VL-Embedding-2B 图文/文文相似，500 图配对）。

### 1.2 客户端预缩放

机制：服务端每请求做 JPEG 解码 + resize（CPU），C16 并发下 16 路预处理成为显著瓶颈；
移到客户端（cv2 bilinear + smart_resize f32 对齐服务端语义）后服务端零预处理。
收益：C16b **-12.8%（筛选）/ -11.6%（全量）**，C1 -2.8%。
质量代价：二次压缩像素微变——缩放算法选择影响 bigram：cv2-bilinear 0.678（最贴近服务端路径，采纳）
> lanczos 0.517 ≈ PIL-bicubic 0.516。

### 1.3 encoder cudagraph

`--compilation-config '{"cudagraph_mm_encoder":true}'`：视觉编码器图捕获。
C1 -5.7% / C16s -7.4%。注意平台差异：在另一 ARM 平台（sm_121）上同操作为 +12% 恶化——
图捕获的收益/代价依赖平台调度结构，必须实测。

### 1.4 被否决的视觉路线

- **inductor 编译 ViT**：全档 +1.9%/+10.9%/+17.2%（C1/C16b/C16s）——编译对该 ViT 结构是负优化。
- **运行时 FP8 ViT**（W8A8 动态量化 MLP+merger）：质量过（bigram 0.561）但 batch +9~14%
  （per-token 量化开销随 batch 放大）。
- **TensorRT ViT 探针**：grid_thw shape-tensor 输入触发 TRT 内部错误（10.x/11.x 同错，根因是图结构
  而非版本），将 grid 烘焙为常量重导出后构建成功：**3.50ms vs torch eager 15.29ms = 4.37x**（rel_L2 0.116）。
  但集成 ROI 低：ViT 占 C1 端到端仅 7.9%（serving 内已被 flash-attn + encoder CG 压过 eager 一半），
  TRT 最多再省 5.9ms（C1 -5.7% 上限），且烘焙图单图固定 grid、C16b 逐图串行反而更慢。
  bf16/fp8 引擎延迟与误差完全相同 → 该"fp8"引擎实际未用 FP8 kernel。
- **encoder cudagraph 预算扫描**（20480/40960/vision_items32）：C256b +2.3%（噪声边缘）、C16b -1.1% → 否决。

## 2. 模型与量化

- **GPTQ-Int4**：C1 -5.0%（kernel busy 3151ms vs bf16 3697ms/30req，-15%——int4 权重流量减半直接兑现），
  C16 +1.5%（GEMM 形态变化），与视觉预算/CG 叠加后全档胜。Marlin W4A16 kernel 成为第一瓶颈（C1 53.6%）。
- **FP8 整模型权重**：C1 126 vs bf16 127（-0.8%，噪声级），C16 +3.4%——Ada 上 FP8 权重无结构优势
  （与另一平台的 -29% 相反）。否决。
- **KV cache FP8**：+0.9~4.9% 全档恶化（短上下文 ~400 tok，KV 非瓶颈）。否决。
- **ngram 投机解码**（×5）：全档 +20.8~26.9%——caption 任务输出高度模板化但草稿验证开销超过收益。否决。

## 3. lm_head 系列（C1 延迟与显存）

背景数据：lm_head BF16 GEMM 每步读 508MB，占 GPTQ 配置每步权重流量 ~63%——单点最大访存项。

### 3.1 FP8 lm_head 运行时补丁

绕开引擎量化加载路径（tied embedding 结构下 ParallelLMHead 量化加载是死路），运行时内存量化
（权重只读）+ `_scaled_mm` RowWise：per-token 动态激活缩放 + per-vocab-token 权重缩放（509MB→254MB）。
微基准（sm_89，N=248320×K=1024，实测带宽 940GB/s）：BF16 M=1 0.50ms（=访存地板）vs
**FP8 e4m3 0.27ms（1.85x）**；M=16 1.96x；M=600 1.9x——FP8 kernel 恰在访存地板。
全量：C1 -2.0% / C16b -2.8% / C16s -1.0% / C4b -3.6%；p99 同步改善（C1 157→151ms）。
正确性：合成权重 M=1 argmax 100%；真实模型贪心 40 图差异全为同义改写级（rel_L2 3.75% 微扰致近平局步
采样轨迹发散，属预期）。

### 3.2 词表裁剪（v2 → v3）

机制：lm_head 权重按保留 token id 行切片（index_select）→ FP8 → 小 GEMM → scatter 回全词表零张量；
下游 sampler/detokenizer 零改动；集外 token logits=0，采样器回退集内最优。

- **v2（观测并集，5,168 id）**：1500 条域内生成观测到的全部 token ∪ EOS。
  收益：C16b -3.7%，C1 中性（scatter 开销抵消 GEMM 收益——C1 decode 非 lm_head 主导）。
  509MB→5MB 读量。
- **覆盖审计（关键发现）**：用未裁剪全词表 head 在同 500 图生成，**3.0% 的 token 位置、52.6% 的 caption
  想要集外 token**（13.65% 的唯一 id）——观测并集漏掉了"模型想写但这批语料没写到"的长尾
  （电商常用词如"电池/对比/蜂窝"+ 拉丁品牌碎片 + 繁体变体）。
- **v3（领域语料增强，71,104 id）**：v2 ∪ 审计集外 ∪ 公开中文图文语料（Noah-Wukong train0 分片，
  315 万行）BPE 词表（70,597 id）。
  （溯源说明：测试图片与词表语料同出自该公开数据集——分别为图片侧/文本侧；
  对真正跨域场景，覆盖率估计可能略低。）
  - 假设检验：Wukong 词表覆盖审计集外需求的 **85.8%**（位置加权 86.2%）——领域文本语料对
    caption 观测并集的盲区覆盖高度有效；
  - 未覆盖的 75 个 id **全为拉丁字母碎片**（品牌/型号英文残片）——汉字过滤语料的天然盲区，
    需生产方自有商品库语料补齐；
  - 效果：集外率 **3.0% → 0.064%（47x 下降）**，踩中 caption 52.6%→1.6%；
  - 速度：71k 行与 5k 行、与全词表在 C8b 档全部中性（36.24 vs 36.11 vs 36.02 img/s）——
    **词表大小与速度无关，覆盖最大化是免费的**；
  - 质量：v3 输出与未裁剪输出 bigram 0.539/0.506 = 同配置噪声底线（0.525/121 identical）——
    **质量中性坐实**；v2 则有可测表面偏移（0.448/43）。
- type-token 增长参考：500 条 caption → 3,884 唯一 token；幂律拟合在未饱和区退化（b≈1.1），不可外推。

## 4. Kernel 级

### 4.1 Marlin int4 GEMM 剖析（ncu 仲裁）

- serving 态真实读数（`--cache-control none` + 大 skip 数）：纯 kernel **5.1-7.4us**，
  **DRAM 带宽占用 0%、L2 命中 83-93%**——权重 L2 驻留（4090 的 96MB L2 + 单 GEMM 足迹 1-4MB），
  decode 非带宽瓶颈；
- 真瓶颈 = latency/issue：occupancy 8-16%（register/shared-memory 限制每 SM 仅 1 block），
  64% stall 在 math pipeline 等待——Marlin 为大 M 吞吐设计，M≤4 的 GEMV 下严重过配；
- **测量陷阱**：ncu 默认 cache-flush 下同 kernel 读数 113-124us（15-20x 伪影）——
  不带 `--cache-control none` 的 profiling 结论全部作废；
- L2 驻留范式评估：单 GEMM 热/冷差 15-20x，但 serving 态已天然 L2 驻留（DRAM 0%），
  显式 L2 persistence（窗口上限 ~72MB < 权重总量）对本尺度模型无增量空间——
  该范式在 7B+（权重 ≫ L2）或长上下文/多租户场景才是一阶杠杆。

### 4.2 FA2 num_splits=1 补丁

禁 flash-attention 的 split-KV + combine 两段式（原占 C1 kernel 时间 7.2%；combine 20.3us/次偏慢，
head_dim 256）。**同机交错 A/B：C1 96.25→94.6ms = -1.7%**；C16/C128 噪声带内中性；质量 100/100 过。
教训：早期跨时段 A/B 读出 -5~7%，同机交错复测仅 -1.7%——**跨时段基线漂移可达 ±2.4%，
只有同机交错 A/B 有效**（见 ../METHODOLOGY.md）。

### 4.3 CUBLASLT_WORKSPACE_SIZE=32MiB

更大 workspace → cuBLASLt 选择更优批量 GEMM 算法：C16s -7.2%（筛选）。64MiB 反效果（+2~4%）排除。
profiling 佐证：C16 GEMM 家族占 45% 且部分跑 sm_80 世代 kernel，算法选择敏感。

### 4.4 Triton 自研 int4 GEMV 原型（关闭）

真实 GPTQ 权重、M=1/4 下对比 Marlin：o 投影 3.71us（胜 1.5-2x）/ qkv 4.80us（持平）/
gate_up 9.28us、down 9.93us（负）。混合结果 → 快速集成路径关闭；稳赢需 Marlin 级手写 CUDA（数天工程）。
副产品：Triton python 侧启动开销 ~17us/launch——**必须 CUDA graph 计时才见 kernel 真相**。

### 4.5 时间结构（C1 与饱和）

- C1（kineto eager 微基准）：marlin ~0.87ms/step GPU（96 launches：24 层 × 4 投影）+ ViT 9.4ms/req
  + **host gap ~21ms/req（~23%）** + prefill ~10ms；EngineCore CPU 87-90% 持续 → decode ~1.5ms/step
  中 host Python 循环占大头。配置杠杆全部 exhaust（异步调度 ✗ / breakable-CG OFF ✗ / CPU governor ✗
  本就睿频 / 进程内零 IPC ✗ ±1.5%）——vLLM 0.36 架构内 host 开销无解。
- 饱和结构：C128→C256 步时翻倍而吞吐持平（76.8→78.0 img/s）= decode 聚合硬顶 ~2964 tok/s；
  C128+ 时 70%+ 时间在 prefill——**天花板在 prefill 侧与 decode 聚合侧，不在单 kernel**。

## 5. Serving 配置旋钮（全部实测）

| 旋钮 | 结果 | 状态 |
|---|---|---|
| `--async-scheduling` | 全档 +6~20% | 否决 |
| `--max-num-batched-tokens` 512/1024/2048 | 三档全中性（默认 1024；单请求 prefill ~300 tok 单步必容，chunk 大小无关） | 关闭 |
| mnbt 2048/8192/16384、gpu-mem-util 0.7 | 全灭或中性 | 否决 |
| breakable cudagraph OFF | C1 +23.5% | 否决 |
| mm-encoder FP8 attention | 需 SM 100/103（B200 级），sm_89 硬件不支持 | 不可用 |
| GDN 状态 dtype fp16/bf16 | 中性 ±1.4%；int8/fp8 后端不支持 | 关闭 |
| CPU  governor / 进程亲和 | 零损失（饱和态仅需 ~2-2.5 核，0.03-0.05 core·s/img）——GPU-bound 实锤 | 无操作 |

## 6. 到达模式与客户端整形（尾延主轴）

同一引擎、同一预算，三种到达模式下的尾延差异是结构性的（机制：continuous batching 的
prefill/decode 混排——新请求 prefill 与在飞 decode 同 step，含 prefill 的 step 长 2-4x）。
完整数据见 BENCHMARKS.md §4-6。要点：

- **波次同步（burst）**：整波齐发齐收，批次同构无混排 → 同并发 p99 最紧、吞吐最高；
- **标准闭环（staggered）**：worker 自时钟，新请求随机插入 → 同并发 p99 ≈ burst 的 2 倍；
- **开环随机（poisson）**：指数到达成团 + ρ→1 队列增长 → 尾延最肥；
- **网关微批窗口（固定 W ms flush）**：无效——波次时长（200-400ms）≫ 窗口（20-100ms），
  波次彼此重叠，混排原样回归，只白加缓冲等待（低 λ 档 p99 反劣化 +43~49ms）；
- **限流准入（paced，在飞 ≤K，波次同步释放）**：高 λ 下 p99 回收 100-300ms
  （λ40：746→463ms；λ60：964→607ms），但不改变容量前沿；
  **运维警示：K < λ×S（排空速率 < 到达速率）时缓冲线性增长，p99 崩溃（实测 2620ms）**；
- **GPU 利用率佐证**：波次档 67%（p95 97%）/ 闭环 54% / 开环 49% / 无约束饱和 82%（p95 100%）——
  尾延约束下容量缺口是"负载形态不喂卡"，非算力不足。

## 7. 引擎横向对比（客观数据）

| 场景 | vLLM 0.36 combo | 小 VLM 专用引擎（Tokenomos, Apache-2.0）library batch | 其 OpenAI server |
|---|---|---|---|
| C1 延迟 | **93.9ms** | 155.1ms | 205.9ms |
| C16 burst | **259.5ms @ 52.1 img/s** | （仅 batch 模式） | 305.7ms @ 40.0 |
| 离线 batch500 | 78.0（饱和） | **93.5** | — |

结论：HTTP 并发语义下 vLLM combo 全胜；device-side 调度引擎的 batch 优势（+20%）在 server 化后
完全丧失（每请求线程 + submit/wait 握手 + prep 进程竞争），仅限离线批量管道。

## 8. 优化历程（主测机全量，C16 burst 平均延迟）

BF16+vis1280 **393.2ms** → kfinal **295.6ms**（-24.8%）→ combo **261.3ms @ 50.7 img/s**（-33.5%，吞吐 +48%）
→ combo-v3（ns1 + 预算 256）**240.0ms @ 57.1 img/s**，饱和 **91.3 img/s**（vs BF16 基线 +173%）。
