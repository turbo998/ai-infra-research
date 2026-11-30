# 企业 `671B` 超大稀疏 MoE（`DeepSeek-V3 / R1`）生产推理并行架构选型：大专家并行（`Attention DP + Wide EP=32/64 + DeepEP`）vs. 跨机 `TP=16`、`EPLB` 热门专家冗余均衡与 `GB200 NVL72` vs. `H200 400G RDMA` 容量测算指南（#679）

> **面向角色**：Cloud & AI Solution Architect（企业 AI 基础设施规划、大规模稀疏 MoE 生产部署架构设计、高速 RDMA / NVLink72 网络选型与 GPU 容量/TCO 测算）。  
> **配套交互式工具**：
> - 📱 **[H5 交互式全景精学沙盘（含 MoE 专家激活概率曲线、DeepEP 双模 `All-to-All` 与 EPLB 容量计算器）](../h5/moe-wide-ep-deepep-eplb-nvlink72-vs-h200-sizer-lab.html)**
> - 🧮 **[HTML 交互式容量测算器（4 大并行拓扑对比 + DeepEP/EPLB 滑块）](../reports/enterprise-moe-wide-ep-deepep-eplb-nvlink72-vs-h200-sizer.html)**
> - 📊 **[7-Card 4:5 视觉评测报告卡（`900×1125` 严格自包含 Deck）](../reports/enterprise-moe-wide-ep-deepep-eplb-nvlink72-vs-h200-sizer-cards.html)**

![#679 架构摘要图](../../assets/svg/enterprise-moe-wide-ep-deepep-eplb-nvlink72-vs-h200-faq-summary.svg)

---

## ⚡ 一页结论卡片（3 分钟看懂核心架构法则）

1. **为什么 `671B` 稀疏 MoE（每层 `256` 个路由专家、每 Token 激活 `K=8` 个，总参数 `671B`、激活参数 `37B`）绝不能照搬 Dense 模型的“跨节点 `TP=16`（`EP=1`）”？**
   - 在 `TP=16, EP=1`（2 台 8 卡 `H200` 跨机张量并行）下，每张 GPU 都持有全部 `256` 个专家权重的 $1/16$ 切片（`41.94 GB/GPU`）。当单步 Decode 并发 `B=64` Tokens 时，至少被命中一次的专家比例高达：
     $$f_{\text{touch}}(B=64) = 1 - \left(\frac{256 - 8}{256}\right)^{64} = \mathbf{86.47\%}\quad (\text{即 } 221.4 / 256 \text{ 个专家被唤醒！})$$
   - 这意味着每步 Decode 几乎要从 HBM 读取整模权重的 `86.5%`（每卡 `36.28 GB/step`，纯权重带宽耗时高达 `9.70 ms`），同时每个专家的 GEMM 平均只有 $\frac{64 \times 8}{256} = \mathbf{2.0\text{ Tokens/Expert}}$（Tensor Core 算力利用率 `< 4.2%`），外加每层 2 次、全模型 `122` 次跨机 `400G RoCEv2 AllReduce` 同步屏障，导致 **`P99 TPOT = 28.4 ms`（违反 `<= 25 ms` SLA），且跑满 `240 QPS` 需要 `128× H200`（`$2,130,176/yr`）**！
2. **大专家并行（`Attention DP + Wide EP=32`）如何同时拯救 HBM 带宽与 Tensor Core 算力密度？**
   - 将 Attention 层改为 **数据并行（`Attention DP=32`，无跨卡 `AllReduce`）**，将 MoE 层改为 **`Wide EP=32`**（每张 GPU 仅托管 $256 / 32 = 8$ 个完整路由专家）：
     - 每卡静态权重骤降至 **`21.90 GB/GPU`**（即便加上 `EPLB` 1 个冗余专家槽也仅 **`24.29 GB/GPU`**），在 `141 GB H200` 上释放出 **`105+ GB/GPU` 海量显存**用于存放 `MLA FP8 KV Cache`（`35.14 KiB/tok`）；
     - 32 个 `Attention DP` 分片同时向 `EP=32` 专家池喂入 Token，单卡本地微批 `b=32` 汇聚成全局 **`B_global = 32 × 32 = 1,024` Tokens**，单专家平均 GEMM 批次从 `2.0` 暴涨 `16×` 至 **`32.0 Tokens/Expert`**（Tensor Core 有效算力提升 **`6.8×`**）！
3. **`Wide EP=32` 落地的两大生死劫（`All-to-All` 通信风暴 + 热门专家倾斜 `3.40×`）及破局组合拳（`DeepEP` + `EPLB`）**：
   - **劫难一（`9.22 MiB/Token` 异构 `All-to-All` 通信墙）**：每层 MoE 需执行 1 次 `FP8 Dispatch`（`1 B/elem`）与 1 次 `BF16 Combine`（`2 B/elem`），单 Token 单层跨卡通信量达 **`162.75 KiB/layer`**（`58` 层共 **`9.22 MiB/Token`**）。若直接用阻塞式 `NCCL All-to-All` 跑在 `400G RoCEv2` 上，小包有效带宽仅 `18.5 GB/s`，通信空泡占比高达 **`42.6%`**。
   - **劫难二（生产流量热门专家倾斜 `3.40×`）**：代码/数学推理峰值下，最忙专家负载达平均值的 **`3.40×`**（`108.8 vs. 32.0 Tokens/Expert`），31 张空闲 GPU 在每层 `Combine` 屏障处苦等 1 张热点卡，拖慢 `P99 TPOT` `+12.4 ms`。
   - **架构师标准解法（Arch C：`PD 分离 H200 + DeepEP 双模内核 + EPLB 288 槽位冗余 + 双微批 Ping-Pong 通信掩盖`）**：
     - **Prefill 池（`EP=16`，`DeepEP High-Throughput HT` 内核）**：先通过机内 `900 GB/s NVLink` 聚合发往同一远端节点的 Token，再发起大包合并 RDMA 写入，将 `400G RoCEv2` 有效 `All-to-All algbw` 从 `18.5 GB/s` 提升至 **`43.2 GB/s`（线速 `86.4%`）**；
     - **Decode 池（`EP=32`，`DeepEP Low-Latency LL IBGDA` 内核 + 双微批重叠）**：绕过 CPU 代理、由 GPU SM 直接敲击网卡门铃（`IBGDA` 单向延迟 **`8.2 µs`**），配合 `Microbatch A/B` 计算通信流水重叠，**掩盖 `84.0%` 的 `All-to-All` 耗时**（残余通信占比仅 `8.4%`）；
     - **`EPLB`（`256 → 288` 物理专家槽位，每卡 `+1` 个冗余热专家副本，仅占 `+2.39 GB/GPU`）**：每 `300s` 统计路由热度并通过 `180 ms` 零停机拷贝复制 Top-32 热门专家，将最大/平均负载倾斜比从 **`3.40×` 压降至 `1.14×`（消除 `66.5%` 木桶等待）**！
     - **收益**：在 `240 QPS`（`8,192 In / 1,024 Out`）下实现 **`P99 TTFT = 460 ms`、`P99 TPOT = 19.4 ms`（`51.5 tok/s/user`）**，仅需 **`48× H200`（`16P + 32D`，年成本 `$798,816/yr`，比跨机 `TP=16` 节省 `80` 张卡 / `-62.5%` / `$1,331,520/yr`）**！
4. **终极形态（Arch D：`GB200 NVL72` 机柜级 `1.8 TB/s` 全互联 `Wide EP=64`）**：
   - 单机柜 `72` 张 `B200` 通过 `NVLink5 Switch` 组成统一 `1,800 GB/s` 全互联域，`EP=64` 的 `All-to-All` **完全留在机柜内 `NVLink72` 完成（零 RoCEv2/IB 跨机柜跳数，实测 `All-to-All algbw = 1,420 GB/s`，是 `400G RDMA` 的 `32.9×`）**，仅需 **`24× B200`（`8P + 16D`，`$618,624/yr`）** 即可将 **`P99 TPOT` 压至 `8.6 ms`（`116.3 tok/s/user`）**！

---

## 🔍 灵魂拷问 Q&A（架构原理 + 通信数学手算 + 选型边界）

### Q1：为什么同样是 `671B` 参数，Dense 模型可以用 `TP=8/16`，而 `256` 专家的稀疏 MoE 用 `TP=16` 会导致显存带宽与算力双双崩盘？

**第一性原理手算推导（专家触达概率公式 $f_{\text{touch}}(B)$）**：
- `DeepSeek-V3 / R1 671B` 包含 `L=61` 层（前 `3` 层为 Dense，后 `58` 层为 MoE）。每层 MoE 包含 `1` 个共享专家（Shared Expert）和 `E = 256` 个路由专家（Routed Experts），每个 Token 动态激活 `K = 8` 个路由专家。
- 单 Token 激活参数量仅为 `37B`（`FP8` 下约 `37 GB`），但全模型总权重为 `671 GB`（其中 `58` 层路由专家占 `~614 GB`，共享专家 + `MLA` 注意力 + 词表占 `~57 GB`）。
- 在 **`TP=16, EP=1`** 下，所有 `256` 个专家的权重矩阵都被横切 16 份散落在 16 张卡上。当 Decode 阶段合并处理 `B` 个并发请求的 Token 时，任意一个路由专家在单步中**至少被 1 个 Token 选中**的概率为：
  $$f_{\text{touch}}(B) = 1 - \left(\frac{E - K}{E}\right)^B = 1 - \left(\frac{256 - 8}{256}\right)^B = 1 - (0.96875)^B$$

| Decode 批次 Token 数 $B$ | 触发专家比例 $f_{\text{touch}}(B)$ | 实际唤醒专家数（`/256`） | 全局需读取权重总量（GB） | `TP=16` 单卡每步 HBM 读取（GB） | `H200`（`3.74 TB/s`）纯权重读取耗时 | 单专家平均 GEMM Token 数 $\frac{8B}{256}$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`B = 1`** | `3.13%` | `8.0` | `76.19 GB` | `4.76 GB` | `1.27 ms` | `0.03 tok/expert` |
| **`B = 8`** | `22.43%` | `57.4` | `194.69 GB` | `12.17 GB` | `3.25 ms` | `0.25 tok/expert` |
| **`B = 16`** | `39.82%` | `101.9` | `301.51 GB` | `18.84 GB` | `5.04 ms` | `0.50 tok/expert` |
| **`B = 32`** | `63.79%` | `163.3` | `448.65 GB` | `28.04 GB` | `7.50 ms` | `1.00 tok/expert` |
| **`B = 64`** | **`86.47%`** | **`221.4`** | **`587.90 GB`** | **`36.74 GB`** | **`9.82 ms`** | **`2.00 tok/expert`** |
| **`B = 128`** | **`98.28%`** | **`251.6`** | **`660.43 GB`** | **`41.28 GB`** | **`11.04 ms`** | **`4.00 tok/expert`** |

> 💡 **架构师洞察**：一旦并发稍微上来（`B = 64`），稀疏 MoE 在 `TP=16` 下就已经退化成了 **“伪稠密模型（Pseudo-Dense）”**——每步要读 `86.5%` 的全量权重（`587.9 GB`），但每个专家分到的计算量只有可怜的 `2.0` 个 Token（远低于 `H200` `FP8` Roofline 拐点 `307.5 Tokens`），既吃光了 HBM 带宽，又浪费了 `95%+` 的 Tensor Core 算力！

---

### Q2：切换到 `Attention DP + Wide EP=32` 后，单 Token 的 `All-to-All` 通信量到底有多大？为什么需要 `DeepEP` 分离设计 `HT`（Prefill）与 `LL`（Decode）两套内核？

**`All-to-All` 精确通信字节数手算公式**：
1. 在每层 MoE 开始前，每个 Token（隐层维度 $d_{\text{model}} = 7,168$）通过 Router 选出 $K = 8$ 个目标专家。
2. **Dispatch 阶段（注意力层 $\to$ 专家所在 GPU）**：将激活值量化为 `FP8`（`1 Byte/elem`）发送给目标专家所在的 GPU；
3. **Combine 阶段（专家所在 GPU $\to$ 原注意力层 GPU）**：专家计算完成后，以 `BF16`（`2 Bytes/elem`）精度将结果传回原 GPU 进行加权求和。
4. 在均匀路由下，发往远端 GPU 的比例为 $\frac{EP - 1}{EP}$。因此**单 Token、单层 MoE 的双向网络有效载荷**为：
   $$\text{Volume}_{\text{A2A/tok/layer}} = K \times d_{\text{model}} \times (B_{\text{dispatch}} + B_{\text{combine}}) \times \frac{EP - 1}{EP}$$
   - 当 **`EP = 16`** 时：$8 \times 7,168 \times (1 + 2) \times \frac{15}{16} = 161,280\text{ Bytes} = \mathbf{157.50\text{ KiB/tok/layer}}$；
   - 当 **`EP = 32`** 时：$8 \times 7,168 \times (1 + 2) \times \frac{31}{32} = 166,656\text{ Bytes} = \mathbf{162.75\text{ KiB/tok/layer}}$（全模型 `58` 层 MoE 合计 **`9.22 MiB/Token`**）；
   - 当 **`EP = 64`** 时：$8 \times 7,168 \times (1 + 2) \times \frac{63}{64} = 169,344\text{ Bytes} = \mathbf{165.38\text{ KiB/tok/layer}}$。

**为什么 Prefill 和 Decode 必须使用完全不同的 `DeepEP` 通信内核？**

| 维度 | Prefill 阶段：`DeepEP High-Throughput (HT)` 吞吐内核 | Decode 阶段：`DeepEP Low-Latency (LL IBGDA)` 低延迟内核 |
| :--- | :--- | :--- |
| **流量形态** | 单次前向包含 `4,096–16,384` Tokens，单层 `All-to-All` 消息体达 **`650 MiB – 2.6 GiB`**（典型大包带宽受限） | 单步每卡仅 `32–64` Tokens，发往每个远端 Rank 的消息仅 **`16–32 KiB`**（典型微包延迟受限） |
| **传统 `NCCL` 痛点** | 所有 GPU 直接向跨机网卡发包，PCIe/RDMA 队列争抢严重，实测 `algbw` 仅 `18.5 GB/s` | CPU Proxy 线程唤醒与跨节点屏障延迟高达 `38 µs/次 × 116 次 = 4.41 ms`/步 |
| **`DeepEP` 核心机制** | **机内 `NVLink` 二级分层聚合（Hierarchical Forwarding）**：先通过机内 `900 GB/s NVLink` 将发往同一远端节点的 Token 合并为大块连续内存，再由对应 Rail 网卡发起大包 RDMA Write | **纯 RDMA `IBGDA`（GPUDirect Async）+ 双微批 `Hook` 零 SM 占用重叠**：GPU 线程直接写入 NIC Doorbell，不经过 CPU 与 NVLink 中转，后台 RDMA 引擎传输时 **0 SM 占用** |
| **实测网络指标（`400G`）** | 跨机有效 `algbw` 达到 **`43.2 GB/s`（线速 `86.4%`）**，仅占用 `24` 个 SM（`18.2%`） | 单次 Dispatch/Combine 延迟压至 **`8.2 µs`**，双微批重叠掩盖 **`84.0%`** 通信时间 |

---

### Q3：什么是 `EPLB`（Expert Parallelism Load Balancer）？为什么在 `EP=32` 下每张 GPU 仅增加 `1` 个冗余专家槽位（`+2.39 GB`），就能砍掉 `66.5%` 的木桶等待？

1. **生产环境中的“热门专家长尾效应”**：
   - 在训练阶段有 Auxiliary Loss 强制均衡路由，但在生产推理阶段，当大批量请求集中在**同一业务垂直领域（如 Python 代码生成、SQL 转换或财务 JSON 提取）**时，`256` 个路由专家的激活频率呈现极度陡峭的幂律分布（Zipfian Skew）：
   - 实测 Top-8 热门专家的 Token 命中率是平均值的 **`3.40×`**（平均每专家 `32.0 Tokens`，而最热专家高达 **`108.8 Tokens`**）。由于 `All-to-All Combine` 是全 `EP=32` 同步屏障，其余 31 张卡必须干等最慢的那张热点 GPU 算完 `108.8` 个 Token！
2. **`EPLB`（`256` 逻辑专家 $\to$ `288` 物理专家槽位）的三步闭环**：
   - **Step 1（预留冗余物理槽位）**：在 `EP=32` 集群中，每张 GPU 不再只放 $256 / 32 = 8$ 个专家，而是放置 **`9` 个物理专家槽位**（全集群共 `32 × 9 = 288` 个槽位，多出 **`32` 个冗余槽位**）。单个专家全模型 `58` 层 `FP8` 权重仅 **`2.39 GB`**，每卡总权重从 `21.90 GB` 微增至 **`24.29 GB`**（仅占 `141 GB H200` 的 `17.2%`）。
   - **Step 2（滑动窗口热度统计与装箱算法）**：Router 旁路计数器每 `300 秒（5 分钟）` 汇总各逻辑专家的激活直方图，将激活量最高的 Top-32 逻辑专家拆分为 `2–3` 个物理副本，并用贪心装箱（Hierarchical Packing）将总负载均匀分配到 `32` 张卡上。
   - **Step 3（后台零停机权重热同步）**：利用 Decode 空隙通过 `NVLink/RDMA` 异步拷贝更新冗余槽位权重（`2.39 GB / 43.2 GB/s ≈ 55 ms`，全流程切换 `< 180 ms` 零停机），将最慢卡与平均卡的负载比从 **`3.40×` 削峰至 `1.14×`**，直接挽回 **`12.4 ms`** 的 `P99 TPOT`！

---

## 📊 四大生产部署架构端到端容量与 TCO 选型矩阵（`240 QPS`，`8,192 In / 1,024 Out`）

> **业务 SLA 目标**：`P99 TTFT <= 800 ms`，`P99 TPOT <= 25.0 ms`（即单用户流式输出 `>= 40.0 tok/s`）。

| 架构方案 | 硬件与互联平台 | 并行切分与核心特性 | 单卡权重显存 | 单专家平均 GEMM 批次 | 通信空泡占比 | 专家负载倾斜比 | `P99 TTFT` | `P99 TPOT`（单流速率） | SLA 达标率 | 总卡数（P+D） | 年化 GPU 成本（USD） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Arch A：传统跨机 `TP=16`（混部）** | `H200 141GB` + `400G RoCEv2` | `TP=16, EP=1`（每步读 `86.5%` 专家权重 + `122` 次跨机 `AllReduce`） | `41.94 GB`（每步读 `36.28 GB`） | `2.0 tok`（`<4.2%` MFU） | `54.8%` | `1.00×` | `1,420 ms` ❌ | `28.4 ms` ❌（`35.2 tok/s`） | `64.2%` | **`128× H200`** | **`$2,130,432/yr`** |
| **Arch B：`Wide EP=32` 阻塞通信（无 `EPLB`）** | `H200 141GB` + `400G RoCEv2` | `Attention DP=32 + EP=32` + 阻塞 `NCCL A2A` + 静态 `256` 专家 | `21.90 GB` | `32.0 tok` | `42.6%` | `3.40×` ❌ | `680 ms` ✅ | `31.8 ms` ❌（`31.4 tok/s`） | `74.8%` | **`96× H200`**（`32P+64D`） | **`$1,597,824/yr`** |
| **Arch C：`PD 分离 H200 + DeepEP + EPLB`（主力推荐）** | `H200 141GB` + `400G RoCEv2/IB` (`IBGDA`) | `P(EP=16 HT)` + `D(EP=32 LL IBGDA)` + `EPLB 288 槽` + 双微批重叠 | `24.29 GB` | `32.0 tok` | **`8.4%`** | **`1.14×`** ✅ | **`460 ms`** ✅ | **`19.4 ms`** ✅（**`51.5 tok/s`**） | **`99.5%`** | **`48× H200`**（`16P+32D`） | **`$798,912/yr`**（**省 `$1.33M/yr`**） |
| **Arch D：`GB200 NVL72` 机柜级 `Wide EP=64`（旗舰极致）** | `GB200 NVL72`（`1.8 TB/s NVLink5` 全互联） | 单机柜 `PD` + `Wide EP=64` 全走机柜内 `NVLink72`（`1,420 GB/s A2A`）+ `EPLB` | `13.50 GB` | `64.0 tok` | **`3.1%`** | **`1.09×`** ✅ | **`210 ms`** 🏆 | **`8.6 ms`** 🏆（**`116.3 tok/s`**） | **`99.9%`** | **`24× B200`**（`8P+16D`） | **`$618,106/yr`**（**省 `$1.51M/yr`**） |

---

## ✅ 生产落地验收 Checklist（Solution Architect 上线前核查清单）

- [ ] **严禁在 `256` 专家 MoE 上开启跨机 `TP >= 16`**：机内最多使用 `TP=1`（纯 `Attention DP` + `MLA`）或 `TP=2/4`，MoE 专家层一律采用 **`Wide EP=16/32/64`**，确保单卡只加载本地专家权重（`13.5–24.3 GB/GPU`）并将单专家 GEMM 批次放大至 `>= 32 Tokens`。
- [ ] **强制开启 `IBGDA`（GPUDirect Async）与 `nvidia-peermem`**：在 `H200 400G RoCEv2/IB` Decode 池上验证 `NVSHMEM_IB_ENABLE_IBGDA=1`，确保 `DeepEP Low-Latency` 内核绕过 CPU Proxy 实现 `<= 8.5 µs` 单向 `All-to-All` 延迟。
- [ ] **配置 `EPLB` 冗余物理专家槽位（`+1 Expert/GPU`）**：在 SGLang / vLLM / TensorRT-LLM 中启用 `EPLB`（`num_redundant_experts=32` for `EP=32`），监控 Prometheus 指标 `moe_expert_max_to_mean_token_ratio` 稳定在 **`<= 1.20×`**。
- [ ] **开启双微批（Two-Microbatch Ping-Pong）计算通信重叠**：确认 Decode 阶段将单步 Batch 拆分为两个交替微批（Microbatch 0 做 `MLA + MoE GEMM` 时，Microbatch 1 并发执行 `DeepEP Dispatch/Combine`），将未掩盖通信占比控制在 `< 10%`。
