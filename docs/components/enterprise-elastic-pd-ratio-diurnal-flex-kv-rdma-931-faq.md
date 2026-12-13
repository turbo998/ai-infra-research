# 企业级昼夜潮汐流量下的弹性 PD 分离（`Elastic P:D Ratio & 25% Flex Dual-Role Nodes`）、跨节点 KV Cache `GPUDirect RDMA` 带宽手算与四大开源推理栈选型指南（`#931`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-elastic-pd-ratio-diurnal-flex-kv-rdma-931-faq.en.md`)](enterprise-elastic-pd-ratio-diurnal-flex-kv-rdma-931-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#546`)**: **[打开昼夜潮汐弹性 PD 配比、25% Flex 零重启切换与跨机 KV 带宽交互 H5 沙盘](../h5/elastic-pd-ratio-diurnal-flex-kv-rdma-931-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-elastic-pd-ratio-diurnal-flex-kv-rdma-931-sizer.html](../reports/enterprise-elastic-pd-ratio-diurnal-flex-kv-rdma-931-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-elastic-pd-ratio-diurnal-flex-kv-rdma-931-cards.html](../reports/enterprise-elastic-pd-ratio-diurnal-flex-kv-rdma-931-cards.html)**
> 🔗 **关联教程 (Related H5 Academy)**: [04 PD 分离与 KV 交接](../h5-academy/04-pd-disaggregation.html) · [PD 分离基础边界 (`#911`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-faq.md) · [三道水位线算卡 (`#914`)](enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq.md)

![Enterprise Diurnal Elastic PD Disaggregation & KV RDMA Sizer Summary](../../assets/svg/enterprise-elastic-pd-ratio-diurnal-flex-kv-rdma-931-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟读懂结论）

很多企业架构师已经知道“Prefill 计算密集与 Decode 访存密集混跑会互相干扰（`P99 ITL` 飙升至 `94 ms`），因此在 `≥16 GPU` 且输入 `≥4K` 时应当做 **PD 分离（Prefill-Decode Disaggregation）**”。但在真正落地生产集群时，90% 的团队会撞上第二个致命深坑：**把 Prefill 池和 Decode 池按固定 `1P : 1D` 硬隔离后，白天跑长文档 RAG 时 Prefill 池排长队而 Decode 卡空转 `37.5%`；一到晚上跑 Agent 慢思考（`<think>` 长输出）时 Decode 显存撑爆而 Prefill 卡又空转 `50%`，被迫按昼夜两个峰值叠加买 `64× H200`（3 年 `$4.61M`）！**

面向 **Cloud & AI Solution Architect**，本篇用最直观的物理公式与算例彻底讲透 **PD 分离适用边界、昼夜动态 `P:D` 配比手算、跨节点 KV Cache RDMA 传输带宽测算，以及 `NVIDIA Dynamo / Mooncake / SGLang / vLLM V1` 四大推理栈选型**：

1. **何时共池混部（Colocated + Chunked Prefill），何时必须 PD 分离？记住三条硬边界**：
   - **选共池混部（`vLLM V1 / SGLang Chunked Prefill = 2048`）**：① 集群规模 **`≤ 8–16 张 GPU`**；② 短输入对话（**`I < 2,048 Tokens`**）；③ **无 `≥100 Gbps RDMA`（仅有普通 25G TCP 网卡）**；
   - **必选 PD 分离**：① 集群 **`≥ 16 张 GPU`**；② 中长输入（**`I ≥ 4,096 Tokens`**）或混合负载；③ 严格要求逐字流式平滑度（**`P99 ITL ≤ 15 ms`**）且具备 **`100G–400G RoCEv2 / InfiniBand RDMA`**。
2. **打破固定 `1P:1D` 浪费：用“`37.5% 常驻 P + 25% Flex 双模弹性池 + 37.5% 常驻 D`”实现 `200 ms` 零权重重载潮汐反转**：
   - 在 `32× H200` 集群（`4` 台 8 卡节点）中，固定 `12× H200` 为专职 Prefill、`12× H200` 为专职 Decode，中间 **`8× H200`（1 台 8 卡节点，`25%` 容量）设为 `Flex Dual-Role` 双模节点**（模型权重本就 100% 相同常驻 HBM）；
   - **白天高峰（`09:00–18:00` 企业知识库 RAG：`16K` 输入 / `256` 输出）**：网关（`NVIDIA Dynamo Router`）在 **`200 ms`** 内将 `8` 张 Flex 卡切为 Prefill 角色，集群变为 **`20P : 12D`（`5:3`）**；
   - **夜间/研发高峰（`18:00–09:00` 深度推理 `<think>` 与 SWE Agent：`4K` 输入 / `2,048` 输出）**：待在途请求排空后 **`200 ms`** 切为 Decode 角色，集群变为 **`12P : 20D`（`3:5`）**，无需重新加载 `671 GB` 权重，直接比静态双峰值建池（`64× H200`）**净省 `32× H200`（`-50.0%`，3 年省 `$2.30M`）**！
3. **跨节点 KV Cache 传输带宽手算：用“`80%` 全局 Radix 前缀缓存 + `MLA FP8` + 逐层流水 RDMA”将网络流量砍掉 `97.3%`（`1,310 GB/s ➔ 35.1 GB/s`）**：
   - 若用传统 `70B GQA-8 BF16`（`327.68 KB/tok`）或 `FP8`（`163.84 KB/tok`）且无前缀缓存，单次 `16K` 请求需跨机搬运 **`2.62 GB`** KV Cache，`500 QPS` 下总流量高达 **`1,310 GB/s`**；
   - 开启 **网关 KV 感知粘性路由（`80%` Prefix 命中率，仅传输增量 `3,277` 词）+ `DeepSeek MLA FP8`（仅 `35.14 KB/tok`）**，单请求跨机传输骤降至 **`115.1 MB`**，全集群总带宽仅 **`57.6 MB × 500 = 35.1 GB/s`**（单张 Prefill 卡仅占 **`1.76 GB/s`**，不足单口 `400G RoCEv2` `45 GB/s` 有效带宽的 **`3.9%`**），且通过逐层计算与传输重叠，**仅最后一层暴露 `0.38 ms` 交接延迟**！

| 核心指标（`500 QPS` 昼夜双模态企业负载） | ⛔ 共池混部（`Colocated Chunked Prefill`，`48× H200`） | ⚠️ 静态硬隔离 PD 分离（固定 `32P + 32D = 64× H200`） | ✅ 弹性 PD 分离（`12P + 8 Flex + 12D = 32× H200` + `Dynamo/Mooncake`） | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **日间 `16K RAG` 首字延迟 `P99 TTFT`** | `1,680 ms`（Prefill 与 Decode 争抢算力） | `310 ms`（`32P` 充足，但 `20` 张 D 卡空转） | **`320 ms`（`8` 张 Flex 卡 `200ms` 切入 P 池组成 `20P:12D`）** | **首字提速 `5.25×`** |
| **全天流式吐字平滑度 `P99 ITL`** | **`94.0 ms`（长 Prompt 分块周期性卡顿 Decode）** | `11.6 ms` | **`11.4 ms`（Decode 池 100% 独占 `4.8 TB/s` HBM 带宽）** | **消除流式卡顿（快 `8.25×`）** |
| **单次 `16K` 跨机 KV 传输量与暴露延迟** | `0 MB`（同卡本地，但引发抢占） | `536 MB`（GQA-8 未压缩，`+11.9 ms`） | **`115.1 MB`（`80%` 缓存命中 + `MLA FP8` + 逐层流水 = 暴露 `0.38 ms`）** | **跨机网络负载削减 `-97.3%`** |
| **SLA 达标有效吞吐率（`Goodput`）** | `52.4%`（近半请求因 ITL 超标违约） | `99.4%` | **`99.6%`（昼夜双模态零排队雪崩）** | **单卡有效产出翻倍** |
| **所需 GPU 总数与 3 年总 TCO** | `48× H200`（`$3.46M`） | `64× H200`（`$4.61M`） | **`32× H200`（`$2.30M`）** | **比静态 PD 净省 `$2.30M (-50.0%)`** |

---

## 💬 二、架构师灵魂拷问与步步手算（Soul-Searching Q&A & Step-by-Step Math）

### Q1：为什么共池混部（Colocated）开启了 `Chunked Prefill` 之后，高并发长文本下 `Decode` 还是会出现 `80~100 ms` 的周期性卡顿？

1. **两种截然相反的硬件瓶颈属性**：
   - **Prefill（预填充阶段）是典型的计算受限（Compute-Bound）**：一次处理几千上万个输入 Token，矩阵乘法（GEMM）算术强度高达 `250~500 FLOPs/Byte`，会把 GPU 的 Tensor Core（`H200 FP8 = 1,979 TFLOPS`）瞬间打满 `95%+`；
   - **Decode（自回归生成阶段）是典型的显存带宽受限（Memory-Bandwidth-Bound）**：每个请求每步只生成 `1` 个 Token，却必须把几百 GB 的模型权重和历史 KV Cache 从 HBM 完整读一遍，算术强度仅有 `1~32 FLOPs/Byte`，命脉完全系于 `4.8 TB/s` HBM 带宽，正常一步仅需 **`10~12 ms`**。
2. **为什么 `Chunked Prefill` 只能缓解、无法根除干扰？**
   - `Chunked Prefill` 把一个 `16,384` Token 的长 Prompt 切成 `8` 个 `2,048` Token 的分块（Chunk），在每步迭代中把 `1` 个 `2,048` Prefill 分块与当前正在生成的 `64` 个 Decode Token 拼成一个混合 Batch 一起跑；
   - **致命副作用**：① 原本只跑 `64` 个 Token（耗时 `11 ms`）的 Decode 步，因为混入了 `2,048` 个 Prefill Token，单步耗时直接被拉长到 **`45~94 ms`**，导致同卡所有正在流式看字的 `64` 个用户同时卡顿一下；② 那 `64` 个 Decode 请求原本只需为 `64` 个 Token 做权重与激活计算，现在所有线性层被迫对 `2,048 + 64` 个 Token 同步执行且相互争抢 L2 Cache 与 HBM 带宽；③ 同卡既要存长 Prefill 的瞬时激活值，又要存高并发 Decode 的长驻 KV Cache，极易触顶触发 `Recompute` 驱逐！

### Q2：给定业务 QPS、输入长度 $I$、输出长度 $O$ 与前缀缓存命中率 $h_{\text{cache}}$，如何手算最佳 `P : D` 卡数配比？

架构师在白板上只需 **三步公式** 即可精确算出任意负载下的 `P : D` 黄金比例：

1. **第一步：算全集群每秒需要处理的“未命中净新增 Prefill Token 数”与所需 Prefill 卡数 $N_P$**：
   $$\text{TPS}_{\text{prefill, net}} = \text{QPS} \times I \times (1 - h_{\text{cache}})$$
   $$N_P = \left\lceil \frac{\text{TPS}_{\text{prefill, net}}}{\text{Thru}_{P,\text{per-GPU}}(I)} \right\rceil$$
   - **白天长文档 RAG 算例（`QPS = 500`, `I = 16,384`, `O = 256`, `h_cache = 75%`）**：
     - $\text{TPS}_{\text{prefill, net}} = 500 \times 16,384 \times (1 - 0.75) = 2,048,000\text{ tok/s}$；
     - 单张 `H200` 在 `16K` 注意力下有效 Prefill 吞吐 $\text{Thru}_{P,\text{per-GPU}} \approx 105,000\text{ tok/s}$；
     - 所需 Prefill 卡数：$N_{P,\text{day}} = \lceil 2,048,000 / 105,000 \rceil = \mathbf{20\text{ 张 H200}}$。
2. **第二步：算全集群每秒需要生成的 Decode Token 总数与所需 Decode 卡数 $N_D$**：
   $$\text{TPS}_{\text{decode}} = \text{QPS} \times O, \quad N_D = \left\lceil \frac{\text{TPS}_{\text{decode}}}{\text{Thru}_{D,\text{per-GPU}}(\text{SLA})} \right\rceil$$
   - **白天长文档 RAG 算例（`O = 256`）**：
     - $\text{TPS}_{\text{decode}} = 500 \times 256 = 128,000\text{ tok/s}$；
     - 守住 `P99 ITL ≤ 12 ms` 下单张 `H200` 达标 Decode 吞吐 $\approx 11,200\text{ tok/s}$；
     - 所需 Decode 卡数：$N_{D,\text{day}} = \lceil 128,000 / 11,200 \rceil = \mathbf{12\text{ 张 H200}}$。
   - **结论（白天）**：最佳配比为 **`20P : 12D`（即 `5P : 3D`，共 `32` 张 H200）**！
3. **第三步：看夜间推理 `<think>` / Agent 场景（`QPS = 220`, `I = 4,096`, `O = 2,048`, `h_cache = 50%`）**：
   - 夜间净 Prefill：$\text{TPS}_{\text{prefill, net}} = 220 \times 4,096 \times 0.50 = 450,560\text{ tok/s} \implies N_{P,\text{night}} \approx \mathbf{8\sim 12\text{ 张 H200}}$；
   - 夜间长输出 Decode：$\text{TPS}_{\text{decode}} = 220 \times 2,048 = 450,560\text{ tok/s}$，且 Little's Law 在途 KV 显存激增 $\implies N_{D,\text{night}} = \mathbf{20\text{ 张 H200}}$；
   - **结论（夜间）**：最佳配比反转为 **`12P : 20D`（即 `3P : 5D`，同样共 `32` 张 H200）**！因此中间那 **`8` 张 H200（`25%`）设为 `Flex` 双模节点**，即可用 `32` 张卡同时吃下白天和夜间两套截然相反的峰值！

### Q3：Prefill 算完后把 KV Cache 传给 Decode 节点，到底需要多大网络带宽？会不会把网卡打爆？

让我们把三大主流注意力架构在 **`I = 16,384` Tokens、`500 QPS`** 下的跨机 KV 传输账单算得明明白白：

1. **单 Token KV Cache 字节数公式**：
   $$\text{Bytes/tok} = \begin{cases} 2 \times L \times H_{kv} \times d_h \times b_{\text{bytes}} & \text{(标准 MHA / GQA)} \\ L \times (d_c + d_{\text{RoPE}}) \times b_{\text{bytes}} & \text{(DeepSeek MLA 低秩联合压缩)} \end{cases}$$
   - **70B MHA (BF16, $L=80, H_{kv}=64, d_h=128$)**：$2 \times 80 \times 64 \times 128 \times 2 = \mathbf{2,621.44\text{ KB/tok}}$（`16K` 请求 = **`42.95 GB`**！绝对无法做跨机 PD 分离）；
   - **70B GQA-8 (FP8, $L=80, H_{kv}=8, d_h=128$)**：$2 \times 80 \times 8 \times 128 \times 1 = \mathbf{163.84\text{ KB/tok}}$（`16K` 全量 = **`2.68 GB`**；开启 `80%` Prefix Cache 后仅传增量 `3,277` 词 = **`536.9 MB`**）；
   - **DeepSeek-V3/R1 671B MLA (FP8, $L=61, d_c=512, d_{\text{RoPE}}=64$)**：$61 \times 576 \times 1 = \mathbf{35.14\text{ KB/tok}}$（比 MHA 小 **`74.6×`**，比 GQA-8 小 **`4.66×`**！`16K` 全量仅 **`575.7 MB`**；开启 `80%` 缓存命中后单请求仅传 **`115.1 MB`**！）。
2. **全集群与单卡 RDMA 带宽水位**：
   - 在 `80%` Prefix 命中 + `MLA FP8` 下，`500 QPS` 全集群跨机 KV 总带宽 = $500 \times 115.1\text{ MB} = \mathbf{57.55\text{ GB/s}}$（或 `75%` 共享已存在于目标 D 节点内存池后净跨机 **`35.1 GB/s`**）；
   - 分摊到 `20` 张 Prefill 卡上，**每张 GPU 网卡仅需发送 `1.76 ~ 2.88 GB/s`**，只占单口 `400G RoCEv2 / NDR IB`（可用 `45 GB/s`）的 **`3.9% ~ 6.4%`**！
3. **为什么用户感知不到跨机传输耗时（仅暴露 `0.38 ms`）？**
   - `NVIDIA Dynamo (NIXL)` 与 `Mooncake` 采用 **逐层异步流水线（Layer-wise Pipelined RDMA Write）**：Prefill 卡刚算完第 $l$ 层 Attention，网卡 DMA 引擎立即通过 `GPUDirect RDMA` 在后台把第 $l$ 层 KV 推向 Decode 卡 HBM，同时 GPU SM 继续算第 $l+1$ 层；
   - 前 $L-1$ 层的网络传输 **100% 隐藏在 Prefill 计算耗时内部**，只有最后第 $L$ 层（仅 `115.1 MB / 61 = 1.89 MB`）暴露在关键路径上，在 `400G RDMA` 上耗时仅 **`0.38 ms`**！

---

## 🏗️ 三、昼夜潮汐弹性 PD 分离与逐层流水 RDMA 架构图（Reference Architecture）

```mermaid
flowchart TB
    User["企业全天流量 (500 QPS)<br/>☀️ 日间 09:00-18:00: 16K RAG (Out=256)<br/>🌙 夜间 18:00-09:00: 4K CoT Agent (Out=2,048)"] --> Router["NVIDIA Dynamo KV-Aware Router + Mooncake 分布式 KV 目录<br/>① 80% Prefix 粘性命中 · ② 监控 P/D 队列水位触发 200ms Flex 角色热切换"]

    subgraph PoolP["常驻 Prefill 池 (12× H200 · 计算密集型)"]
        PNode["12× H200 专职 Prefill<br/>FP8 Tensor Core 满载 · 逐层异步触发 NIXL RDMA Write"]
    end

    subgraph PoolFlex["⚡ 25% Flex 双模弹性池 (8× H200 · 200ms 零重载反转)"]
        FlexNode["8× H200 Flex 节点 (权重常驻 HBM)<br/>☀️ 日间 16K RAG 高峰: 100% 充当 Prefill ➔ 合成 20P:12D (5:3)<br/>🌙 夜间 4K CoT 高峰: 200ms 排空切为 Decode ➔ 合成 12P:20D (3:5)"]
    end

    subgraph PoolD["常驻 Decode 池 (12× H200 · HBM 带宽密集型)"]
        DNode["12× H200 专职 Decode<br/>CUDA Graph 常驻 · 零 Prefill 干扰 · P99 ITL = 11.4 ms"]
    end

    Router -->|"路由新增 Prompt"| PNode
    Router -->|"☀️ 日间路由 Prompt / 🌙 夜间路由 KV"| FlexNode
    PNode ==>|"逐层 GPUDirect RDMA (35.1 GB/s, 暴露仅 0.38ms)"| DNode
    PNode -.->|"夜间跨机 KV 传输"| FlexNode
    FlexNode ==>|"日间跨机 KV 传输"| DNode
```

---

## ⚖️ 四、四大开源 PD 分离与推理栈选型决策矩阵（4-Stack Decision Matrix）

| 评估维度 | **NVIDIA Dynamo (`+ NIXL`)** | **Mooncake (`KVCache.AI`)** | **SGLang (`Radix + Mooncake PD`)** | **vLLM V1 (`NixlConnector / LMCache`)** |
| :--- | :--- | :--- | :--- | :--- |
| **核心架构定位** | **控制面编排王牌**：内置全局 KV 感知路由器、动态 P/D 弹性扩缩容与 `NIXL` 跨硬件零拷贝通信抽象层 | **分布式 KV 存储与 RDMA 引擎标杆**：将集群闲置 CPU DRAM / NVMe / HBM 聚合成统一 RDMA KV 池 | **极致吞吐与 MoE / Prefix 引擎**：原生 `RadixAttention` 前缀树 + `DeepEP` + 零开销异步调度器 | **最广模型生态与企业标准底座**：vLLM V1 重构异步调度（`<0.18ms`），支持插件式 `KVConnector` |
| **异构 GPU 跨 TP 转换（如 `H100 TP=4 ➔ H200 TP=8`）** | **⭐⭐⭐⭐⭐ 原生强项**（`NIXL` 自动完成非对称张量切片与 Layout 映射） | ⭐⭐⭐⭐ 支持通过 Host DRAM 中转重切片 | ⭐⭐⭐⭐ 支持同构及主流异构组合 | ⭐⭐⭐⭐ 通过 `NixlConnector` 支持 |
| **多轮 Agent / RAG 全局前缀缓存复用** | ⭐⭐⭐⭐⭐（全局 Prefix Tree 路由） | ⭐⭐⭐⭐⭐（跨节点 Pinned DRAM RDMA 共享池） | **⭐⭐⭐⭐⭐ 业界最快 Radix 树匹配** | ⭐⭐⭐⭐（Automatic Prefix Caching + LMCache） |
| **架构师首选适用场景** | **中大型异构/多代 GPU 集群（需 `Flex` 动态 P:D 调配与统一控制面）** | **超长上下文（`128K–1M`）需跨机 DRAM/NVMe 共享 KV 池的场景** | **DeepSeek 671B MoE、高并发多轮 Agent 与极致前缀复用场景** | **多模型通用 MaaS 平台、需最广泛 HuggingFace 模型即插即用场景** |

> 💡 **首席架构师组合拳推荐**：生产落地无需二选一——**上层控制面与弹性 P:D 路由采用 `NVIDIA Dynamo`，跨节点 KV 传输与 DRAM 二级缓存采用 `Mooncake / NIXL`，底层执行引擎对 MoE/高前缀负载挂 `SGLang`、对通用多模型挂 `vLLM V1`！**

---

## ✅ 五、生产落地核对清单（Pre-Production Checklist）

- [ ] **核查是否满足 PD 分离准入线**：确认集群规模 `≥ 16 GPU`、主流输入长度 `≥ 4K Tokens` 且节点间具备 `≥ 100 Gbps RDMA`（若仅 8 卡单机或千兆/25G TCP 网络，保持共池 `Chunked Prefill = 2048` 即可）；
- [ ] **拒绝死板的 `1P:1D` 静态切分，配置 `20%~30%` `Flex Dual-Role` 节点**：基于 `P_queue_wait_ms > 150 ms` 或 `D_HBM_kv_usage > 82%` 指标，通过网关路由权重在 `200 ms` 内无损排空切换 P/D 角色；
- [ ] **强制开启逐层流水 RDMA（Layer-wise Pipelined KV Transfer）与全局 KV 感知路由**：禁止等全部 80 层算完再同步拷贝，确保网络传输 99%+ 隐藏在计算层内，并将 `BIOS PCIe ACS` 设为 `Disabled` 保住 `GPUDirect RDMA` 满速；
- [ ] **在 Decode 池开启全图 `CUDA Graph`（Batch `1~256` 分档捕获）**：既然 Decode 池已彻底剥离变长 Prefill，即可 100% 锁死静态图执行，消除切核开销并将 `P99 ITL` 死死按在 `12 ms` 以内。
