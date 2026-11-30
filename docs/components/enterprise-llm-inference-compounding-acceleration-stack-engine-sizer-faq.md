# 【里程碑 `#680 🏆`】企业大模型推理加速全栈乘数效应（`PD 分离` × `分布式 KV 池` × `EAGLE-3/MTP 投机解码` × `5D 并行` × `FP8/NVFP4 量化`）耦合干渉矩阵、开源引擎选型（`SGLang` vs. `vLLM v1` vs. `TensorRT-LLM` vs. `NVIDIA Dynamo`）与 `TPM / PTU / GPU` 全景定容指南

> **语言 / Language**: **简体中文** | [English](./enterprise-llm-inference-compounding-acceleration-stack-engine-sizer-faq.en.md)  
> **交互式精读与沙盘**: [📱 H5 交互精读学习页](../h5/llm-inference-compounding-acceleration-stack-engine-sizer-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-llm-inference-compounding-acceleration-stack-engine-sizer.html) · [🃏 7-Card 4:5 视觉评测报告](../reports/enterprise-llm-inference-compounding-acceleration-stack-engine-sizer-cards.html) · [🔬 可复核 Python 模型 (`#680`)](../../experiments/enterprise_llm_inference_compounding_acceleration_stack_engine_sizer/README.md)

![#680 推理加速五层乘数效应、耦合干渉矩阵与开源引擎选型总览图](../../assets/svg/enterprise-llm-inference-compounding-acceleration-stack-engine-faq-summary.svg)

---

## 1. 3 分钟核心结论卡片（Executive Takeaways）

在完成前序单点专题（`#669` 超长上下文 `USP`、`#676` 多 LoRA 混部、`#677` `LMCache/Mooncake` 分布式 KV 池、`#678` `EAGLE-3/MTP` 投机解码、`#679` `671B` 稀疏 MoE `Wide-EP + DeepEP + EPLB`）后，企业 **Cloud & AI Solution Architect** 在立项评审中最常遭遇的终极灵魂拷问是：
> **“既然 `FP8 量化` 提速 `1.65×`、`PD 分离` 提速 `1.48×`、`分布式 KV 池` 提速 `2.15×`、`投机解码` 提速 `2.68×`、`非对称 TP/Wide-EP` 提速 `1.62×`，为什么把这 5 项加速技术同时打开，集群吞吐并没有线性相乘提升 `22.79×`，甚至在错误叠配时（如 `静态 γ=5 Draft + W4A16 INT4 + 阻塞式 EP`），`P99 TPOT` 反而从 `24.8 ms` 恶化到 `27.6 ms`？”**

| 架构方案（面向 `300 QPS` 企业 RAG + 深度推理，`16,384` 输入 / `1,024` 输出，`P99 TTFT ≤ 500 ms`，`P99 TPOT ≤ 18.0 ms`） | 资源规模 (`PTU` / `H200`) | KV 复用率 / 投机步进 $\Omega$ | `P99 TTFT` / `P99 TPOT` | 单流生成速率 (`1/TPOT`) | SLA Goodput 达标率 | 年度总拥有成本 (`Annual TCO`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Arch A：公有云预留吞吐 (`Cloud Managed PTU`)**<br>按 `1× 输入 + 4× 输出` 折算 `368.64M 加权 TPM` | **`980 PTUs`** | `52.0%` / `1.00` | `640.0 ms` ✕ / `21.5 ms` ✕ | `46.5 tok/s` | `78.4%` | **`$2,940,000 / 年`**<br>(`$0.303 / 1M Out Tok`) |
| **Arch B：传统单池混部基线 (`Co-located vLLM`)**<br>`TP=8` 混部、无跨节点 KV 池、无 `PD`、无投机解码 | **`160× H200`** | `24.5%` / `1.00` | `1,840.0 ms` ✕ / `24.8 ms` ✕ | `40.3 tok/s` | `48.2%` | **`$2,663,040 / 年`**<br>(`$0.275 / 1M Out Tok`) |
| **Arch C：盲目全开反模式 (`Over-Stacked Anti-Pattern`)**<br>混部 + 静态 $\gamma=5$ 草稿 + `W4A16 INT4` 反量化 + 阻塞 `EP` | **`96× H200`** | `62.0%` / `1.54` | `790.0 ms` ✕ / **`27.6 ms` ✕ (劣化!)** | `36.2 tok/s` | `61.5%` | **`$1,597,824 / 年`**<br>(`$0.165 / 1M Out Tok`) |
| **★ Arch D：Roofline 耦合感知五层黄金加速栈**<br>`NVIDIA Dynamo + Mooncake PD 分离` + `L2 400G RDMA KV 池 (88.5%)` + `非对称 P(TP=4)/D(TP=2)` + `动态门控 MTP (γ=2, Ω=2.24)` + `原生 FP8` | **`44× H200`**<br>(`12P + 32D`) | **`88.5%` / `2.24`** | **`285.0 ms` ✓ / `13.8 ms` ✓** | **`72.5 tok/s`** | **`99.6%` ✓** | **`$732,336 / 年`**<br>(**省卡 `72.5%`，较 PTU 年省 `$220.8万`**) |

---

## 2. 灵魂拷问 Q&A：从业务流量到 `TPM / TPS / PTU / GPU` 全链路手算与加速栈耦合定律

### Q1：如何把业务侧提交的 `QPS` 与上下文长度，精确换算为 `单流 TPS`、`集群总 TPS`、`Input/Output TPM`、公有云 `PTU` 以及自建 `GPU` 卡数？

很多架构师在汇报时把 **`单用户流式生成速度 (Single-Stream TPS)`** 与 **`集群总吞吐 (Cluster Total TPS)`** 混为一谈，导致容量测算偏差 `10×` 以上。在 `300 QPS`、平均输入 $L_{\text{in}} = 16,384\text{ tokens}$、平均输出 $L_{\text{out}} = 1,024\text{ tokens}$、SLA 要求 `P99 TTFT ≤ 500 ms` 且 `P99 TPOT ≤ 18.0 ms` 的企业级场景下，标准五步换算公式如下：

1. **单请求流式生成速率（Single-Stream User TPS）—— 决定交互体感与 `TPOT` 水位**：
   $$\text{TPS}_{\text{user}} = \frac{1,000\text{ ms/s}}{\text{TPOT (ms)}} \implies \text{当 SLA 要求 }\text{TPOT} \le 18.0\text{ ms 时，单流速率必须 }\ge \mathbf{55.6\text{ tokens/s/user}}$$
   > ⚠️ **架构铁律**：单流 $\text{TPS}_{\text{user}}$ 受限于单步 **HBM 显存带宽与跨卡 `AllReduce / All-to-All` 通信延迟**，靠横向增加 Replica 副本数**无法提升**单流 $\text{TPS}_{\text{user}}$，只能通过 **`PD 分离` + `原生 FP8` + `小 TP / DeepEP LL` + `EAGLE-3/MTP 投机解码 ($\Omega = 2.24$)`** 将 `P99 TPOT` 压至 **`13.8 ms` (`72.5 tok/s/user`)**。

2. **集群级总吞吐（Cluster Input / Output TPS & TPM）—— 决定总算力与带宽消耗**：
   $$\text{TPS}_{\text{in,cluster}} = \text{QPS} \times L_{\text{in}} = 300 \times 16,384 = \mathbf{4,915,200\text{ input tok/s}} \implies \text{TPM}_{\text{in}} = 4.9152\text{M} \times 60 = \mathbf{294.91\text{M Input TPM}}$$
   $$\text{TPS}_{\text{out,cluster}} = \text{QPS} \times L_{\text{out}} = 300 \times 1,024 = \mathbf{307,200\text{ output tok/s}} \implies \text{TPM}_{\text{out}} = 0.3072\text{M} \times 60 = \mathbf{18.43\text{M Output TPM}}$$
   $$\text{TPM}_{\text{total,unweighted}} = 294.91\text{M} + 18.43\text{M} = \mathbf{313.34\text{M Total TPM}}$$

3. **公有云预留吞吐（Cloud Provisioned Throughput Units, `PTU`）折算公式**：
   主流云厂商（如 Azure OpenAI / Foundry PTU、AWS Bedrock Provisioned Throughput）由于 Decode 阶段单 Token 消耗的 GPU 时钟周期远高于 Prefill，普遍对输出 Token 采用 **`4×`（或 `3×–5×`）算力折算权重**：
   $$\text{TPM}_{\text{weighted}} = \text{TPM}_{\text{in}} + 4.0 \times \text{TPM}_{\text{out}} = 294.91\text{M} + 4 \times 18.432\text{M} = \mathbf{368.64\text{M Weighted TPM}}$$
   以旗舰 `70B/MoE` 模型每 `1 PTU` 承载约 `376,163 Weighted TPM`（含突发水位余量）、年化协议价 `$3,000 / PTU / 年` 计算：
   $$N_{\text{PTU}} = \left\lceil \frac{368,640,000}{376,163} \right\rceil = \mathbf{980\text{ PTUs}} \implies \text{年化成本} = 980 \times \$3,000 = \mathbf{\$2,940,000 / \text{年}}$$

4. **基于 Little's Law 的在途并发槽位（In-Flight Concurrency $C_{\text{active}}$）与 KV 显存池下界**：
   在 **Arch D**（`TTFT = 0.285 s`，单请求总生成时间 $T_{\text{decode}} = 1,024 \times 0.0138\text{ s} = 14.13\text{ s}$）下：
   $$C_{\text{active}} = \lambda \times W = 300\text{ req/s} \times (0.285 + 14.131)\text{ s} = \mathbf{4,325\text{ 个并发活跃会话}}$$
   若采用 `Llama-3.3-70B-FP8`（`FP8 KV = 160 KiB/tok`），平均驻留长度 $\bar{L}_{\text{kv}} = 16,384 + 512 = 16,896\text{ tok}$（单会话 **`2.58 GiB`**），则全集群活跃 KV 总量达 **`11.15 TiB`**；通过 `PD 分离` + `L1 HBM + L2 400G RDMA Host DDR5 共享池`（`88.5%` 前缀与 `CacheBlend` RAG 块复用），`32` 张 Decode `H200`（`16× TP=2` 副本，每副本承载 `270` 并发但共享系统级/知识库前缀块）即可在安全水位内稳定承载。

---

### Q2：为什么 5 大加速技术不能直接相乘（`22.79×` 幻觉），哪些组合会产生“破坏性干渉（$\eta_{i,j} < 1$）”，哪些会产生“建设性共振（$\eta_{i,j} > 1$）”？

大模型推理只有三个不可逾越的物理天花板：**① HBM 显存带宽（`H200` 实测有效 `3.74 TB/s`）**、**② TensorCore 算力屋脊（`H200 FP8` 实测有效 `1,150 TFLOPS`，屋脊拐点 $I_{\text{ridge}} = 307.5\text{ tokens/pass}$）**、**③ 节点间 RDMA 网络带宽与包延迟（`400G RoCEv2/IB` 单网口有效 `43.2 GB/s`，`IBGDA` 延迟 `8.2 µs`）**。
当两项加速技术同时争抢同一个物理瓶颈时，就会发生破坏性干渉（$\eta_{i,j} < 1.0$）；反之，当一项技术恰好消除另一项技术的瓶颈时，就会产生超线性共振（$\eta_{i,j} > 1.0$）：

| 耦合技术对 (`Layer i` $\times$ `Layer j`) | 耦合系数 $\eta_{i,j}$ | 作用性质 | 物理机理与生产实测表现 | SA 架构配置铁律 |
| :--- | :--- | :--- | :--- | :--- |
| **`PD 分离` $\times$ `L2 400G RDMA 分布式 KV 池` (`LMCache / Mooncake`)** | **`1.34×`** | **✅ 建设性共振** | `400G GPUDirect RDMA / NIXL` 零拷贝通道同时承担“跨实例拉取历史 KV（`88.5%` 命中，流水掩盖后仅暴露 `12.1 ms`）”与“P→D KV 传输”，使 Prefill 算力需求骤降 `88.5%`，Prefill 节点数缩减 **`3.6×`** | 凡部署 `PD 分离`，必须同步开启基于 `NIXL / Mooncake` 的 L2 Host DDR5 共享 KV 池 |
| **`PD 分离` $\times$ `非对称并行切分` (`P: TP=4/EP=16` vs `D: TP=2/EP=32`)** | **`1.28×`** | **✅ 建设性共振** | 彻底消除混部架构下 `Chunked Prefill` 对 Decode 的 `+14.2 ms` 周期性抢占抖动；Prefill 专注跑满 TensorCore（`MFU 64.8%`），Decode 专注跑满 HBM 带宽与 `DeepEP LL` | 严禁在 `PD 分离` 后仍对 P 池和 D 池使用相同的 `TP/EP` 拓扑 |
| **`原生 FP8 / NVFP4` $\times$ `动态门控 MTP 投机解码 ($\gamma=2$)`** | **`1.19×`** | **✅ 建设性共振** | `FP8` 将 `H200` 验证算力屋脊拐点翻倍至 **`307.5 tok/pass`**，使得 $B=32$ 下同时验证 $\gamma+1=3$ 个 Token（$M_v = 96 \ll 307.5$）完全落在带宽受限区，零算力惩罚白拿 **`2.24×`** 步进增益 | 投机解码必须搭配硬件原生 `FP8 (Hopper)` 或 `NVFP4 (Blackwell)` 执行 |
| **⛔ `激进静态草稿 ($\gamma=5$)` $\times$ `高并发 Batch / Wide-EP All-to-All`** | **`0.58×`** | **⛔ 破坏性干渉** | 在 $B=48$ 下静态开启 $\gamma=5$ 使单步验证 Token 暴涨 `6×`（$M_v = 288 \approx 307.5$ 撞上算力墙），且在 `MoE EP=32` 下把 `DeepEP LL` 的 `All-to-All` 包体积放大 `6×`（延迟从 `8.2 µs` 劣化至 `29.4 µs`），导致 **Arch C** 的 `P99 TPOT` 恶化至 **`27.6 ms`** | 高并发或 `Wide-EP` 下严禁静态开启 $\gamma \ge 4$；必须采用 **原生 `MTP ($\gamma=1\text{–}2$)` + 动态 $\gamma(B)$ 门控** |
| **⛔ `W4A16 INT4 仅权重量化` $\times$ `高并发 Decode / 长上下文 Prefill`** | **`0.81×`** | **⛔ 破坏性干渉** | `AWQ/GPTQ W4A16` 虽省一半权重显存，但在计算时需在寄存器内实时执行 `INT4 → FP16` 反量化；当 $M_v > 128$ 或长 Prefill 时，反量化指令阻塞 TensorCore 达 **`+21%`**，反比原生 `W8A8 FP8` 更慢 | 在具备 `FP8` TensorCore 的 `H100/H200` 上，主力生产池一律优先选 **`W8A8 FP8`** 而非 `W4A16 INT4` |
| **⛔ `未合并多 LoRA (S-LoRA)` $\times$ `投机解码 / 256 专家 MoE`** | **`0.64×`** | **⛔ 破坏性干渉** | 在 `256` 个路由专家或 `5` 步投机草稿上动态索引不同租户的 LoRA A/B 矩阵，导致 `BGMV` 算子碎片化与 `+38%` 启动开销 | `500+` 多租户 `S-LoRA` 应部署在独立 Dense `8B–70B` 池；对 `> 18.5 QPS` 头部租户直接合并权重 |

---

### Q3：`vLLM v1`、`SGLang`、`TensorRT-LLM` 与 `NVIDIA Dynamo + Mooncake` 四大主流推理栈该如何选型？

在企业生产落地中，不应将所有负载强塞进单一引擎，而应根据模型架构（Dense vs. MoE）、长尾延迟 SLA 与多租户形态按矩阵选型：

| 选型维度 | `vLLM v1` (`APC + Chunked Prefill + Punica`) | `SGLang` (`RadixAttention + DeepEP + Native MTP`) | `TensorRT-LLM` (`C++ Executor + FP8/NVFP4`) | `NVIDIA Dynamo + Mooncake Store`（全栈编排控制面 + `SGLang/vLLM` 工作节点） |
| :--- | :--- | :--- | :--- | :--- |
| **核心架构优势** | 生态最广、Day-0 新模型支持最快、`S-LoRA/Punica` 多适配器分页池最成熟 | **`RadixAttention` 前缀树复用 + 原生 `DeepEP HT/LL` 双微批重叠 + 零开销调度器** | 极致单卡/单机 C++ 图编译优化，Blackwell `NVFP4` 与 Hopper `FP8` 内核性能天花板 | **集群级全局 KV 感知路由（Smart KV Router）+ `NIXL 400G RDMA` 零拷贝传输 + 动态 P:D 扩缩容** |
| **Dense `70B-FP8` 单卡有效吞吐** | `615 tok/s/GPU` | `690 tok/s/GPU` | **`735 tok/s/GPU`** | **`748 tok/s/GPU`**（叠加热点前缀路由与 `PD` 解耦） |
| **Sparse MoE `671B-FP8` 单卡有效吞吐** | `310 tok/s/GPU` | **`585 tok/s/GPU`** (`DeepEP + EPLB + MTP`) | `560 tok/s/GPU` | **`640 tok/s/GPU`**（`Mooncake` 全局 KV 池 + `SGLang` `Wide-EP` 后端） |
| **多轮 Agent / RAG KV 综合复用率** | `74.0%`（块级 Hash APC） | `86.5%`（Radix 树动态前缀匹配） | `72.0%` | **`91.4%`**（跨实例 L2 RDMA 共享池 + `CacheBlend` 非前缀块复用） |
| **多 LoRA 动态混部能力** | **★ 极强（单节点 `500+` 活跃 Adapter）** | 中等（建议 `≤ 64` Adapter） | 中等（需预编译 Engine Rank） | **★ 混合路由（将多 LoRA 流量路由至 `vLLM` 池，MoE/Agent 流量路由至 `SGLang` 池）** |
| **适用首选场景** | 多业务线通用 Dense 模型服务、`500` 租户多 LoRA 平台、快速 POC 验证 | **`DeepSeek-V3/R1 671B`、`Qwen3-MoE`、多步 Agent 树搜索、结构化 JSON 强约束输出** | 对单流 `P99 TPOT < 8 ms` 有严苛要求且模型固定的核心底座（尤其 `GB200 NVL72`） | **`≥ 32 卡` 企业级生产智算集群、长上下文 RAG + 代码 Agent 主力生产底座** |

---

## 3. 生产落地核对清单（SA Pre-Production Verification Checklist）

- [ ] **1. 统一採用四维容量度量衡（杜绝混淆单流 TPS 与集群 TPM）**：在立项文档中同时锁定 **① 单流生成下界 $\text{TPS}_{\text{user}} = 1000/\text{TPOT}_{\text{SLA}}$**、**② 集群吞吐 $\text{TPM}_{\text{in}} / \text{TPM}_{\text{out}}$**、**③ 公有云 `4×` 输出加权 `PTU` 对标基线**、以及 **④ Little's Law 峰值并发 KV 显存水位**。
- [ ] **2. 执行加速层耦合冲突审查（Orthogonality Audit）**：严禁在 `Wide-EP` 或高并发 Decode ($B > 32$) 池静态开启 $\gamma \ge 4$ 的外部 Draft 模型，统一采用 **原生 `MTP ($\gamma=1\text{–}2$)` + 动态 Batch 门控 $\gamma(B)$**；在 Hopper/Blackwell 集群全面以 **原生 `W8A8 FP8 / NVFP4`** 替代 `W4A16 INT4`。
- [ ] **3. 打通 `PD 分离` 与 `L2 400G GPUDirect RDMA KV 池` 的共享零拷贝网络底座**：验证 `NIXL / Mooncake Store` 在 `400G RoCEv2/IB` 下的端到端拉取带宽 $\ge 35\text{ GB/s} \gg B_{\text{crit}}$，确保 `16K–32K` 上下文跨实例 KV 命中率 $\ge 85\%$ 且暴露传输延迟 $< 15\text{ ms}$。
- [ ] **4. 按负载特征实施双引擎分层编排（`NVIDIA Dynamo` 路由 + `SGLang / vLLM` 后端）**：将 `671B MoE` 与高频 Agentic RAG 流量调度至 `SGLang (RadixAttention + DeepEP + EPLB)` 池，将海量长尾微调租户调度至 `vLLM v1 (S-LoRA/Punica)` 池。
