# 企业级四大主流开源模型家族（`Dense 32B/70B` vs. `Qwen3-235B-A22B` vs. `Llama-4 Maverick 400B-A17B` vs. `DeepSeek-V3/R1 671B-A37B`）架构参数拆解、并行切分（`TP / PP / Attention DP / Expert EP`）与三道水位线算卡指南（`#932`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-faq.en.md`)](enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#547`)**: **[打开四大开源模型家族参数对比、TP/PP/DP/EP 并行切分与实时算卡 H5 沙盘](../h5/model-family-llama4-qwen3-deepseek-parallelism-932-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-sizer.html](../reports/enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-cards.html](../reports/enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-cards.html)**
> 🔗 **关联教程 (Related H5 Academy)**: [05 并行与加速](../h5-academy/05-parallelism-acceleration.html) · [并行加速基础 (`#912`)](enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-932-faq.md) · [三道水位线算卡 (`#914`)](enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq.md)

![Enterprise Model Families & TP/DP/EP Parallelism Sizer Summary](../../assets/svg/enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟看懂选型与切分）

企业架构师在做私有化大模型选型时，最常被问到的一个问题是：**“现在开源界有 `Qwen3-32B`、`Llama-3.3-70B`（稠密 Dense），又有 `Qwen3-235B-A22B`、`Llama-4 Maverick (400B-A17B)`（中大型 MoE），还有满血 `DeepSeek-V3/R1 (671B-A37B)`（超大规模 MoE）。为什么 `235B` 参数的模型吐字速度居然比 `70B` 还快近一倍？不同模型到底最少要几张卡、该用 `TP` 还是 `DP×EP` 切分？”**

本篇把当前企业生产最主流的 **四大开源模型家族内部架构参数、KV Cache 字节数、最小起步卡数与最佳并行切分方案** 浓缩为一页纸物理铁律：

1. **第一性原理：总参数量 $P_{\text{total}}$ 决定“需要多少显存才装得下（VRAM 水位）”，而每词激活参数量 $P_{\text{active}}$ 决定“单用户吐字有多快（HBM 带宽水位与 `TPOT`）”！**
   - **稠密模型 `Llama-3.3-70B / Qwen2.5-72B (Dense)`**：总参数 `70B` = 激活参数 `70B`（`100%` 激活）。`FP8` 权重占 `70 GB`，但每生成 1 个词必须从 HBM 搬运全部 `70 GB` 权重，`4× H200 (TP=4)` 下理论单流 `TPOT = 8.8 ms`（`113.6 tok/s`）；
   - **中等甜点 MoE `Qwen3-235B-A22B (128 专家选 8)`**：总参数 `235B`（`FP8` 权重 `235 GB`，仅需 **`4× H200`（`564 GB` 显存）** 即可单机半节点轻松装下！），而每词仅激活 **`22B`（`9.4%`）**！在 `4× H200 (TP=4)` 下每步只需搬运 `22 GB` 权重，单流 `TPOT` 压至 **`4.6 ms`（`217.4 tok/s`，比 `70B Dense` 快 `1.91×`，同时智商达到准旗舰级）**；
   - **多模态中大 MoE `Llama-4 Maverick (400B-A17B, 128 路由专家 + 1 共享专家, iRoPE)`**：总参数 `400B`（`FP8` 权重 `400 GB`，单台 `8× H200` 装下后还剩 `728 GB` 跑 KV Cache），每词仅激活 **`17B`（`4.25%`）**，单机 `TP=8` 下单流 `TPOT` 低至 **`4.1 ms`**；
   - **满血旗舰 MoE `DeepSeek-V3/R1 (671B-A37B, 256 路由专家选 8 + 1 共享专家, MLA)`**：总参数 `671B`（`FP8` 权重 `671 GB` + 原生 `MTP` 头 `14 GB` = `685 GB`），每词激活 **`37B`（`5.5%`）**，凭借 **`MLA` 低秩压缩将每词 KV Cache 压至 `35.14 KB/tok`（比 `GQA-8` 省 `4.66×`）**！
2. **四大并行（`TP / PP / Attention DP / Expert EP`）选型红线：稠密与单机用 `NVLink TP`，跨机 MoE 必用 `Attention DP × Expert EP`！**
   - **严禁跨机 `TP=16`**：`671B` 共 `61` 层，若跨 2 台 8 卡机器开 `TP=16`，每生成 1 个词要跨网线做 $2 \times 61 = \mathbf{122\text{ 次 All-Reduce}}$，每次受制于网卡延迟与 TCP/RDMA 同步，`TPOT` 恶化至 **`46.5 ms`（慢 `3.94×`）**；
   - **满血 `671B MoE` 高吞吐生产标准解**：采用 **`Attention DP = 32 × Expert EP = 32`（`DeepEP` 双微批乒乓重叠隐藏 `96%` All-to-All 通信 + `EPLB` 每卡 `+2.4 GB` 冗余热门专家槽位）+ `128×128 Block-FP8` + `B ≤ 48` 自适应原生 `MTP`**，将单卡有效吞吐从 `420 tok/s` 推升 **`4.48×` 至 `1,880 tok/s/GPU`**，在 `600 QPS` 下将集群从 `96× H200 ($6.91M)` 缩至 **`32× H200 ($2.30M，3 年净省 $4.61M / -66.7%)`**！

| 企业主流开源模型家族（均采用原生 `W8A8 FP8`） | 总参数 $P_{\text{total}}$（FP8 权重显存） | 每词激活参数 $P_{\text{active}}$（激活比） | 单词 KV Cache 大小（`FP8`） | 最小起步硬件与推荐并行切分 | 单流低并发 `TPOT`（吞吐速率） | 企业首选业务定位 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen3-32B` (Dense GQA-8)** | `32B` (`32 GB`) | `32B` (`100%`) | `131.07 KB/tok` ($L=64$) | `1× H200` (`TP=1`) 或 `2× L40S` (`TP=2`) | `5.8 ms` (`172 tok/s`) | 部门级代码补全、意图路由、高并发工单提取 |
| **`Llama-3.3-70B / Qwen2.5-72B` (Dense GQA-8)** | `70B` (`70 GB`) | `70B` (`100%`) | `163.84 KB/tok` ($L=80$) | `2×~4× H200`（机内 `NVLink TP=2/4, DP=4/2`） | `8.8 ms` (`114 tok/s` @ `TP=4`) | 通用企业 RAG、客服坐席 Thinker、合规审计 |
| **`Qwen3-235B-A22B` (MoE 128E Top-8, GQA)** | `235B` (**`235 GB`**) | **`22B` (`9.4%`)** | `188.42 KB/tok` ($L=94$) | **半台机器 `4× H200` (`TP=4` 或 `DP=4×EP=4`)** | **`4.6 ms` (`217 tok/s`)** | **单机最高性价比主力模型（比 70B 快 1.91× 且智商跃升）** |
| **`Llama-4 Maverick` (MoE 400B-A17B, 128E+1S)** | `400B` (**`400 GB`**) | **`17B` (`4.25%`)** | `98.30 KB/tok` ($L=48$, iRoPE) | **单台 `8× H200`（机内 `TP=8` 或 `EP=8`）** | **`4.1 ms` (`244 tok/s`)** | 原生多模态图文理解、超长上下文跨文档对账 |
| **`DeepSeek-V3 / R1` (MoE 671B-A37B, 256E+1S)** | `671B` (**`685 GB` 含 MTP**) | **`37B` (`5.5%`)** | **`35.14 KB/tok` (`MLA`, 省 `4.66×`)** | 起步 `8× H200`；高并发生产 **`32× H200 (DP=32×EP=32)`** | `11.8 ms`（开启 `MTP` 达 **`5.8 ms`**） | **复杂数学/代码/合同 `<think>` 深度推理、蒸馏教师底座** |

---

## 💬 二、架构师灵魂拷问与步步手算（Soul-Searching Q&A & Step-by-Step Math）

### Q1：为什么 `Qwen3-235B-A22B` 参数量是 `70B Dense` 的 `3.36` 倍，在 `4× H200` 上单请求生成反而快 `1.91` 倍？高并发 Batch 变大后还快吗？

1. **低并发（Batch $B = 1 \sim 16$，完全受限于 HBM 显存带宽）**：
   - 在 Decode 阶段，每生成 1 个词的耗时下界由 **“搬运激活权重字节数 ÷ 有效 HBM 带宽”** 决定：
     $$\text{TPOT}_{\min}(B \to 1) \approx \frac{P_{\text{active}} \times b_{\text{bytes}}}{\text{TP} \times \text{BW}_{\text{HBM, eff}}} + T_{\text{comm}}$$
   - 对于 `70B Dense`：$P_{\text{active}} = 70\text{ GB}$，在 `4× H200`（每卡有效带宽 `3.84 TB/s`，总有效带宽 `15.36 TB/s`）上，光读权重就要 $70 / 15.36 = 4.56\text{ ms}$，加上 KV 与机内 All-Reduce 共 **`8.8 ms`**；
   - 对于 `Qwen3-235B-A22B`：虽然 `235 GB` 总权重占了 `4× H200`（`564 GB`）的 `41.7%` 显存，但每个 Token 只路由到 `8` 个专家，只读取 **`22 GB`** 权重！光读权重仅需 $22 / 15.36 = 1.43\text{ ms}$，连同路由与通信总耗时仅 **`4.6 ms`（快 `1.91×`）**！
2. **高并发（Batch $B = 64 \sim 128$，“专家并集效应 Expert Union Effect”必须算清！）**：
   - 架构师千万注意：当 `64` 个不同用户的请求拼成一个 Batch 同时过 MoE 层时，请求 1 激活专家 `{1, 5, ...}`，请求 2 激活专家 `{2, 9, ...}`，**全 Batch 激活的专家并集比例为**：
     $$f_{\text{union}}(B) = 1 - \left(1 - \frac{k}{E}\right)^B$$
   - 以 `128` 选 `8` 为例：当 $B = 1$ 时仅读取 $8/128 = 6.25\%$ 专家权重；当 $B = 32$ 时并集比例升至 $1 - (1 - 8/128)^{32} = \mathbf{87.3\%}$，此时 HBM 几乎要把全部 `235 GB` 权重读一遍！
   - **破局之道**：这正是为什么高并发下大规模 MoE **必须用 `Expert Parallelism (EP)`（如 `EP = 16 / 32`）**——把 `128` 或 `256` 个专家物理拆散到不同 GPU 上（每张 GPU 只持有 `4~8` 个本地专家），彻底消除单卡重复读取全量专家权重的带宽瓶颈！

### Q2：四大并行（`TP`、`PP`、`Attention DP`、`Expert EP`）各自切什么、通信原语是什么、分别改善吞吐还是延迟？

| 并行维度 | 物理切分对象 | 每层通信原语与频次 | 改善的核心指标 | 恶化/付出的代价与硬件红线 |
| :--- | :--- | :--- | :--- | :--- |
| **`TP`（张量并行）** | 将每个 Attention 头与 FFN 矩阵按列/行切到 $N_{\text{TP}}$ 张卡 | 每层 **2 次 `All-Reduce`**（全模型每词 $2L = 122\sim 160$ 次！） | **直接降低单请求 `TTFT` 与 `TPOT` 延迟**（多卡 HBM 带宽并联读权重） | 高频同步阻塞！**严禁跨机开 `TP > 8`**，必须 100% 锁死在单机 `NVLink` 或 `NVL72` 铜背板域内 |
| **`PP`（流水线并行）** | 将 $L=80$ 层按顺序切成 $N_{\text{PP}}$ 段（如每机 20 层） | 仅在段边界发 **1 次点对点 `P2P Send/Recv`**（激活张量极小） | **在无 RDMA 或慢速网络下装下超大模型、提升总吞吐** | **不降低单请求 `TPOT`**（甚至因微批气泡增加 `15%~28%` 延迟），仅适合离线批处理或跨机 Dense `405B` |
| **`Attention DP`（注意力数据并行）** | 不同节点处理不同用户的请求，**各自独立维护本请求的 KV Cache** | Attention 层 **0 跨机通信**！仅在进入 MoE 层前与 `EP` 交接 | **消除跨机 Attention KV 同步开销**，让每张卡独立跑满 FlashAttention | 需要前端挂载 KV 感知前缀路由器（`Dynamo / Envoy GIE`）防缓存碎片 |
| **`Expert EP`（专家并行）** | 将 `256` 个路由专家均匀分散到 $N_{\text{EP}}$ 张卡（每卡仅驻留 $256/N_{\text{EP}}$ 个专家） | 每层 MoE 前后各 1 次 **`All-to-All`（Dispatch 分发 & Combine 聚合）** | **将大 Batch 下每卡需读取的专家权重砍至 $1/N_{\text{EP}}$，吞吐暴涨 `4.48×`** | 依赖 `100G–400G RDMA` 与 **`DeepEP` 双微批重叠 + `EPLB` 热门专家冗余负载均衡** |

### Q3：四大推理加速技术（`MTP/EAGLE-3 投机解码`、`Radix Prefix Caching`、`FP8 vs. W4A16 量化`、`Chunked Prefill`）有没有“开错反而变慢”的死亡反转线？

1. **投机解码（`Native MTP / EAGLE-3`）的 `Batch = 48` 黄金关断线**：
   - 在低中并发（`Batch ≤ 36~48`）时，Decode 严重受限于 HBM 带宽，算力大量闲置。用原生 `MTP` 或 `EAGLE-3` 一次验证 `4` 个候选词（平均接受 $\mathbb{E}[\tau] \approx 2.8\sim 3.1$ 词/步），单流 `TPOT` 从 `11.8 ms` 压至 **`5.8 ms`（提速 `2.03×`）**；
   - **死亡反转线**：当单副本并发 `Batch > 48` 时，每请求额外乘以 `4` 个验证 Token 会让总 Token 数突破 GPU 算力屋顶（Roofline Ridge Point ≈ `256` Tokens），把原本访存受限的 Decode 变成算力受限，**吞吐反而倒退 `-28%`**！生产引擎必须配置 `speculative_max_running_requests = 48` 自动熔断。
2. **量化选型（`W8A8 Block-FP8` vs. `W4A16 AWQ`）的 `Batch = 24` 反转线**：
   - 当单机显存装不下且并发极低（`Batch ≤ 16`）时，`W4A16 AWQ` 权重减半可提速 `1.45×`；
   - **死亡反转线**：在 `H100 / H200` 上，当 `Batch > 24` 时，`W4A16` 必须先在寄存器里把 `INT4` 反量化回 `FP16` 再跑 `16-bit Tensor Core`（算力仅 `989 TFLOPS`），而原生 **`W8A8 Block-FP8` 直接调用 `8-bit Tensor Core`（算力 `1,979 TFLOPS`，翻倍！）且免反量化**，高并发吞吐比 `W4A16` **快 `+31.6%`**！

---

## 🏗️ 三、Dense vs. MoE 最佳并行切分与加速组合架构图（Reference Architecture）

```mermaid
flowchart TB
    subgraph Dense["场景 A: 稠密模型 (Qwen3-32B / Llama-3.3-70B) 或单机中等 MoE (Qwen3-235B-A22B)"]
        D1["单节点内锁死 NVLink TP=2 / TP=4 / TP=8 (900 GB/s 超低延迟 All-Reduce)"]
        D2["跨节点纯副本扩展 DP Replicas (0 跨机张量同步!) + Envoy GIE 前缀粘性路由"]
        D1 --> D2
    end

    subgraph MoE["场景 B: 超大规模稀疏 MoE (DeepSeek-V3/R1 671B-A37B · 4 节点 32×H200)"]
        M1["Attention 层: Attention DP = 32<br/>每张 GPU 独立计算本请求 MLA Attention (35.14 KB/tok, 0 跨卡通信)"]
        M2["MoE 专家层: Expert EP = 32 (256 专家 ÷ 32 卡 = 每卡仅驻留 8 个路由专家 + 1 个 EPLB 热门冗余槽)"]
        M3["DeepEP 双微批乒乓流水 (Two-Microbatch Hook Overlap)<br/>Microbatch A 在 Tensor Core 算专家 FFN 时，Microbatch B 后台跑 GPUDirect RDMA All-to-All (隐藏 96.2% 通信)"]
        M1 --> M2 --> M3
    end
```

---

## ✅ 四、生产落地核对清单（Pre-Production Checklist）

- [ ] **优先用 `Qwen3-235B-A22B (FP8, 4×H200)` 替代传统 `70B Dense` 作为企业主力模型**：同时获得准旗舰级推理精度与 `1.91×` 的单流吐字提速（`4.6 ms` TPOT）；
- [ ] **严禁将 `TP` 切分跨越 8 卡物理机箱边界**：单机 `≤8` 卡用 `NVLink TP`，跨机部署 `671B MoE` 强制切换为 `Attention DP × Expert EP` + `DeepEP` + `EPLB`；
- [ ] **在 Hopper/Blackwell 上高并发生产统一采用 `128×128 Block-Scaled FP8`（或 Blackwell `NVFP4`）**，仅在单机显存硬受限且 `Batch < 16` 时使用 `W4A16 AWQ`；
- [ ] **为投机解码（`MTP / EAGLE-3`）设置 `Batch = 48` 动态关断阈值**，保障早晚低峰极致低延迟、高峰满载高吞吐。
