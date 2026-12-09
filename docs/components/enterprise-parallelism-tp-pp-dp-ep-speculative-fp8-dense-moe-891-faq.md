# 企业级大模型推理并行切分（`TP / PP / Attention-DP / Expert-EP`）通信代价手算、四大无损加速（`MTP/EAGLE-3 · Prefix Cache · Block-FP8/NVFP4`）与 Dense vs. MoE 最优组合选型指南（`#891`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-faq.en.md`)](enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#506`)**: **[打开 TP/PP/DP/EP 并行通信手算、投机解码关断线与量化选型 H5 沙盘](../h5/parallelism-tp-pp-dp-ep-speculative-fp8-891-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-sizer.html](../reports/enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-cards.html](../reports/enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [PD 分离与跨机 KV RDMA 手算 (`#890`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq.md) · [InfiniBand vs. RoCEv2 网络选型](ib-vs-ethernet-roce-selection-faq.md) · [MoE EPLB 动态专家负载均衡](enterprise-moe-eplb-dynamic-expert-load-balancing-deepep-straggler-sizer-faq.md)

![Enterprise Parallelism TP/PP/DP/EP, Speculative Decoding & FP8/NVFP4 Selection Summary](../../assets/svg/enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-faq-summary.svg)

---

## 📌 核心结论速览（Executive Summary）

大模型生产推理的吞吐与延迟表现，80% 取决于**“并行切分方式是否匹配物理互联拓扑”**以及**“加速特性是否在正确的并发区间启用”**。面向 Cloud & AI Solution Architect，本篇给出一页纸定乾坤的 **三大铁律与量化结论**：

1. **铁律一（并行切分红线）：`TP` 锁死机内 NVLink，跨机稠密用 `PP`，跨机稀疏 MoE 用 `Attention-DP × Expert-EP`**：
   - **张量并行（TP）** 每层 Transformer 需要执行 **`2` 次同步 `All-Reduce`**（$L=61\text{–}80$ 层即每生成一个词同步 `122–160` 次）。机内 NVSwitch（`900 GB/s`，单次延迟 `~4.5 μs`）可轻松承载 `TP=4/8`；但一旦跨机走 RoCEv2/IB（单次延迟 `~150 μs`），仅通信空等就高达 **`18.5 ms/tok`**，直接把流式吐字拖垮！
   - 对 **DeepSeek-V3/R1 671B（总参 671B，每词仅激活 37B）**，采用 **`Attention-DP × Expert-EP` + `DeepEP IBGDA` 双微批（Two-Microbatch Ping-Pong）重叠**，把第 A 微批的跨机 `All-to-All` 专家分发完全隐藏在第 B 微批的 Attention/MLA 算力背后（暴露通信仅 `0.52 ms`），单卡 Decode 吞吐比跨机 `TP=16` **暴增 `3.15×`（从 `1,460` 跃升至 `4,600 tok/s/GPU`）**。
2. **铁律二（投机解码动态关断）：`MTP / EAGLE-3` 在中低并发（$B \le 36$）提速 `2.4×`，高并发（$B > 36$）必须自动旁路**：
   - 投机解码利用 Decode 阶段的**空闲 Tensor Core 算力**并行验证 $K$ 个候选词，单步期望出词 $E[\tau] = \frac{1-\alpha^{K+1}}{1-\alpha}$（当 $\alpha=0.82, K=3$ 时每步吐 **`2.86` 个词**）。但当同卡并发 $B > 36$ 时，验证矩阵 $B \times (K+1)$ 撞上算力屋顶，强开投机反而使步耗时翻倍；生产引擎必须配置 **`B_crit = 36` 动态关断门限**。
3. **铁律三（量化精度拐点）：高并发在线服务首选 `128×128 Block-FP8`（或 Blackwell `NVFP4`），切勿盲目迷信 `W4A16 AWQ`**：
   - `W4A16` 虽将权重显存减半，但激活仍是 FP16，运行时必须先反量化再跑 16-bit Tensor Core；当并发 **`Batch > 24`** 时，`W8A8 Block-FP8` 凭借原生 8-bit Tensor Core 算力翻倍，吞吐比 `W4A16` **快 `24%–38%`**，且精度保持 `99.8%`。

| 核心指标（`800 QPS` · `DeepSeek-R1/V3 671B` 在线服务） | ⛔ 反模式：双机跨节点 `TP=16` + `W4A16` + 全天候死开投机 | ⚠️ 常规方案：双机 `TP=8 × PP=2` + `FP8`（无 EP/MTP） | ✅ 推荐方案：`Attention-DP=32 × Expert-EP=32 (DeepEP)` + `Block-FP8` + `B≤36 自适应 MTP` | 架构收益与选型依据 |
| :--- | :--- | :--- | :--- | :--- |
| **每词跨机同步通信耗时** | `18.50 ms/tok`（`122` 次跨网 All-Reduce） | `1.80 ms/tok`（微批流水气泡） | **`0.52 ms/tok`（DeepEP 双微批乒乓隐藏 `96.2%` All-to-All）** | **跨机通信阻塞削减 `-97.2%`** |
| **逐词流式间隔 `P99 ITL`** | `34.8 ms`（严重卡顿） | `15.4 ms` | **`6.4 ms`（中低并发 MTP `2.86` 词/步）/ `11.2 ms`（高峰满载）** | **流式吐字提速 `3.11×–5.44×`** |
| **单张 H200 有效达标吞吐** | `1,460 tok/s/GPU` | `2,240 tok/s/GPU` | **`4,610 tok/s/GPU`（配合 EPLB 消除热门专家倾斜）** | **单卡有效吞吐跃升 `3.16×`** |
| **达标总卡数与 3 年总 TCO** | `112× H200`（**`$8.06M`**） | `72× H200`（`$5.18M`） | **`36× H200`（`$2.59M`，含 `4` 张动态冗余）** | **立省 `76` 张 H200（`-67.9%` / `-$5.47M`）** |

---

## Q1：TP、PP、DP、EP 四种并行切分各自切什么、通什么、改善什么指标？

### 一、四大并行范式物理机理与通信原语总表

| 并行方式 | 显存切分对象 | 每生成 1 个 Token 的通信原语与频次 | 所需网络层级与带宽红线 | 改善的核心指标 | 恶化/代价风险 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TP（张量并行 Tensor Parallelism）** | 切分每一层内的注意力头（$W_Q, W_K, W_V, W_O$）与 FFN 矩阵行列 | 每层 **`2` 次 `All-Reduce`**（整网同步 $2L$ 次，如 80 层 = `160` 次/词） | **强制锁死在机内 NVLink/NVSwitch（`900–1,800 GB/s`）** | **同时降低单请求 TTFT 与 TPOT**（多卡合力算同一请求且聚合 HBM 带宽） | 跨机走普通 RoCE/IB 会引发灾难性微包同步延迟；$TP > H_{kv}$ 时触发 KV 头冗余复制 |
| **PP（流水线并行 Pipeline Parallelism）** | 按层切分（如卡 0 放第 `1–40` 层，卡 1 放第 `41–80` 层） | 仅在阶段边界发生 **`P2P Send/Recv`**（整网仅 $P-1$ 次点对点传输） | **100G–400G RoCEv2 / IB 甚至 PCIe 均可**（通信量极小） | **装下超单机显存的大模型**，跨机扩展吞吐 | **不降低单请求 TPOT**，且微批不足时产生流水线气泡（Bubble $\approx \frac{P-1}{M+P-1}$） |
| **Attention-DP（注意力数据并行）** | Attention 权重每卡（或每机内 TP 组）存完整副本，**不同卡处理不同用户请求** | Attention 层内部 **零跨卡通信（`0` 通信）** | 无特殊要求（配合共享 MoE EP 时走 RDMA） | **线性扩展系统并发 QPS/TPS**，避免 KV 头被过度切碎或复制 | 单卡需承担 Attention 层的权重显存（在 MoE 中仅占总权重的 `<5%`） |
| **Expert-EP（专家并行 Expert Parallelism）** | 将 MoE 每层的 $E_{\text{routed}}$ 个路由专家（如 DeepSeek 256 个专家）均匀分布到 $N_{\text{EP}}$ 张卡上 | 每层 MoE 前后各 **`1` 次 `All-to-All`**（Dispatch 派发 Token + Combine 汇总结果） | **400G/800G InfiniBand / RoCEv2（`IBGDA`）** 或 **GB200 NVL72 铜背板** | **让 671B 超大 MoE 在保持 37B 激活算力成本下驻留显存并高吞吐并发** | 若无双微批重叠会暴露 All-to-All 延迟；热门专家倾斜会导致木桶效应（需配 `EPLB`） |

### 二、为什么 DeepSeek 671B 必须用 `Attention-DP × Expert-EP` 而不是 `TP=16`？

```mermaid
flowchart TB
    subgraph Bad["⛔ 错误切分：双机 16×H200 跨节点纯 TP=16"]
        T1["每层 Attention + 256 个专家全被切成 16 份碎片<br/>(专家矩阵太碎，小 GEMM 算力利用率跌破 18%)"]
        T2["每生成 1 个词触发 2×61 = 122 次跨网 All-Reduce<br/>122 × 152 μs = 18.5 ms 纯网络忙等!"]
        T3["GQA/MLA 头被强切 16 份 → 显存冗余复制，单卡仅 1,460 tok/s"]
        T1 --> T2 --> T3
    end

    subgraph Good["✅ 黄金切分：Attention-DP=32 × Expert-EP=32 + DeepEP 双微批重叠"]
        G1["Attention 层：每张 GPU 独立跑 DP=1 (零跨卡 All-Reduce，MLA KV 零复制)"]
        G2["MoE 专家层：256 个专家分到 32 卡 (每卡仅驻留 8 个完整专家 + 1 个 EPLB 热门冗余槽)"]
        G3["DeepEP IBGDA 双微批乒乓：Microbatch-A 跨网 All-to-All 与 Microbatch-B 本地 MLA/MoE 计算 96.2% 重叠!"]
        G1 --> G2 --> G3
    end
```

---

## Q2：投机解码（MTP / EAGLE-3 / PLD）怎么手算加速比？为什么并发高了反而会变慢？

### 一、单步期望生成词数 $E[\tau]$ 与净加速比公式

设草稿模型（Draft / Native MTP Head）每步向前猜测 $K$ 个候选词，主模型（Target）在 1 次前向传播中并行验证这 $K+1$ 个位置，单位置平均接受率为 $\alpha \in [0, 1]$，则**每次主模型验证步期望吐出的有效 Token 数**为截断几何级数：

$$E[\tau] = \sum_{i=0}^{K} \alpha^i = \frac{1 - \alpha^{K+1}}{1 - \alpha}$$

设草稿头单步开销占主模型单步耗时的比例为 $c_{\text{draft}}$，验证 $K+1$ 个词相比单步 $1$ 个词的算力膨胀系数为 $\gamma(B, K)$，则**端到端 TPOT 净加速比**为：

$$\text{Speedup}(B, K, \alpha) = \frac{E[\tau]}{\gamma(B, K) + K \cdot c_{\text{draft}}}$$

### 二、三大投机解码方案选型与 `Batch = 36` 黄金关断门限

| 投机解码方案 | 额外权重显存 | 典型接受率 $\alpha$（代码/对话） | $K=3$ 期望出词 $E[\tau]$ | 最佳适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **Prompt Lookup Decoding (`PLD` / N-gram)** | **`0.0 GB`（零额外模型）** | 代码修改/RAG 摘录达 `0.78–0.88` | `2.65–3.18 tok/step` | **代码重构（Fast-Apply）、合同摘录、原文引用 RAG**（输入与输出高度重合） |
| **DeepSeek 原生 `MTP`（Multi-Token Prediction）** | 约 `+14B`（FP8 仅 `+14 GB`） | **`0.80–0.86`** | **`2.75–3.08 tok/step`** | **DeepSeek-V3/R1 原生标配**，共享主干隐状态，精度与接受率最高 |
| **自回归轻量头 `EAGLE-3`** | 仅 1 层 Transformer（`<1.5 GB`） | **`0.78–0.85`** | **`2.65–3.02 tok/step`** | **Llama-3.3-70B / Qwen2.5-72B 等无原生 MTP 的稠密/MoE 模型首选** |

- **为什么必须设置 `B_crit = 36` 自动旁路门限**：
  - 当同卡并发 $B = 8$ 时，GPU 处于深度访存受限区，验证 $8 \times 4 = 32$ 个词与验证 $8 \times 1 = 8$ 个词耗时几乎一样（$\gamma \approx 1.08$），代入 $\alpha=0.82, K=3, c_{\text{draft}}=0.04$ 得：
    $$\text{Speedup} = \frac{2.86}{1.08 + 0.12} = \mathbf{2.38\times} \quad (\text{TPOT 从 } 14.8\text{ ms 骤降至 } \mathbf{6.2\text{ ms}})$$
  - 当同卡并发升至 $B = 64$ 时，验证 $64 \times 4 = 256$ 个词早已超过算力拐点，$\gamma$ 飙升至 `2.70+`，净加速比跌破 `1.0×`！因此生产引擎必须配置 `speculative_disable_by_batch_size = 36`。

---

## Q3：Dense（70B/405B）与稀疏 MoE（671B）在不同硬件上的最佳切分与量化配方是什么？

| 模型梯队 | 权重体积（FP8 / INT4） | 推荐硬件与并行切分配方（Prefill vs. Decode） | 推荐量化与加速组合 | 实测级性能基准（H200 / B200） |
| :--- | :--- | :--- | :--- | :--- |
| **Dense 7B–14B**<br/>（Qwen2.5-14B / Phi-4） | `7–14 GB`（FP8） | **单卡 `TP=1` × 多副本 `DP`**（严禁跨卡 TP 白付通信税） | `W8A8 FP8` + `EAGLE-3` + `Prefix Cache` | 单卡 `L40S / H200`：`TPOT 4.5–6.8 ms` |
| **Dense 70B–72B**<br/>（Llama-3.3-70B / Qwen2.5-72B） | `72 GB`（FP8）<br/>`38 GB`（W4A16） | • **高并发生产**：单机 `4× H200`（`TP=4` NVLink）<br/>• **低并发省卡**：单卡 `1× H200` 跑 `W4A16 AWQ`（$B \le 16$） | $B > 24$ 强制选 **`Block-FP8 + FP8 KV`**；$B \le 16$ 可选 `W4A16` | `4× H200 TP=4`：`P99 ITL 10.8 ms`，`3,200 tok/s` |
| **Dense 405B**<br/>（Llama-3.1-405B） | `405 GB`（FP8） | • **单机 `8× H200`（`1,128 GB`）**：机内 **`TP=8`**（零跨机通信，净剩 `560 GB` KV）<br/>• **双机 `16× H100`**：机内 `TP=8` × 跨机 `PP=2` | **`128×128 Block-FP8`** + `EAGLE-3` + `Radix Prefix Cache` | 单机 `8× H200 TP=8` 比双机 H100 `TP8×PP2` 单词成本低 **`36.5%`** |
| **Sparse MoE 671B**<br/>（DeepSeek-V3 / R1） | `671 GB`（FP8）<br/>`336 GB`（NVFP4） | • **起步紧凑池（`16× H200`）**：`TP=8 × PP=2` 或 `DP=16 × EP=16`<br/>• **高吞吐生产池（`32× H200` / `GB200 NVL72`）**：Prefill `TP=8×DP=2` + Decode **`Attention-DP=32 × Expert-EP=32 (DeepEP)`** | **`Block-FP8`（H200）或 `NVFP4`（B200/GB200）+ `EPLB` + `B≤36 原生 MTP`** | `36× H200` 支撑 `800 QPS`，单卡 `4,610 tok/s`，`P99 ITL 6.4–11.2 ms` |

---

## ✅ 生产落地核对清单（SA Production Readiness Checklist）

- [ ] **严禁跨节点开启 `TP > 8`**：检查所有 vLLM / SGLang 启动参数，确保 `tensor_parallel_size` 小于等于单机 NVLink 域卡数（HGX 为 `8`，GB200 NVL72 可扩展至 `16/36/72`），且 satisfies $H_{kv} \pmod{TP} = 0$；
- [ ] **MoE 生产集群强制启用 `DeepEP` + `EPLB`**：开启双微批乒乓通信重叠（`enable_two_batch_overlap=True`）与每 10 分钟滑窗热门专家冗余复制（`enable_eplb=True`）；
- [ ] **配置投机解码动态 Batch 熔断**：将 `speculative_disable_by_batch_size` 设为 `32–36`，确保低峰享受 `2.4×` 极速吐字、高峰自动退回标准自回归保最高吞吐；
- [ ] **高并发（$B > 24$）在线池统一采用 `Block-FP8`**，避免 `W4A16` 反量化算子成为计算瓶颈。
