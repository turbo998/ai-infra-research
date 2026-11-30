# 企业多轮 Agent 与深度研究（Deep Research）三级 KV Cache 生命周期（`HBM3e ↔ L2 Host Pinned DDR5 ↔ L3 RDMA/3FS`）、重算（Re-Prefill）消除与 GPU 容量手算指南（`#669`）

> **阅读指南（3 分钟看懂核心结论，10 分钟掌握多轮会话在途 KV 容量与分级卸载手算）**
> - **交互式 H5 精读页**：[打开 `multiturn-agent-kv-cache-3tier-offload-sizer-lab.html`](../h5/multiturn-agent-kv-cache-3tier-offload-sizer-lab.html)
> - **交互式容量计算器（Sizer）**：[打开 `enterprise-multiturn-agent-kv-cache-3tier-offload-sizer.html`](../reports/enterprise-multiturn-agent-kv-cache-3tier-offload-sizer.html)
> - **7-Card 4:5 视觉评测报告**：[打开 `enterprise-multiturn-agent-kv-cache-3tier-offload-sizer-cards.html`](../reports/enterprise-multiturn-agent-kv-cache-3tier-offload-sizer-cards.html)
> - **English Version**: [Read the English Guide (`#669`)](./enterprise-multiturn-agent-kv-cache-3tier-offload-sizer-faq.en.md)

![Multi-Turn Agent 3-Tier KV Cache Lifecycle Sizer Summary](../../assets/svg/enterprise-multiturn-agent-kv-cache-3tier-offload-sizer-faq-summary.svg)

---

## 一、执行摘要与核心结论（3 分钟速览）

在企业落地多轮工具调用智能体（Agentic RAG、SQL/API 编排、Deep Research 深度研究助手）时，架构师最常遭遇一个隐蔽的算力黑洞：**单次任务平均跨越 `10–15` 轮，上下文从 `8K` 滚雪球增长至 `32K–96K`，且每两轮之间存在长达 `15–30 秒` 的外部工具执行（SQL 查询、浏览器爬取、API 等待）或用户阅读停顿**。以 `800` 个活跃会话（峰值 `40 QPS` 轮次到达、`32K` 平均上下文、`70B Dense GQA` 模型）为例，全量会话的 `BF16 KV Cache` 高达 **`7.81 TB`**（开启 `FP8 KV8` 后仍达 **`3.91 TB`**）：

1. **戳破“纯靠 HBM 显存抗多轮 Agent”的两大极端死胡同**：
   - **死胡同 A（纯 HBM LRU 驱逐 + 每轮全量 `32K` Re-Prefill）**：由于 `8× H200` 仅剩约 `520 GB` 可用 KV 显存，会话在 `20 秒` 工具等待期间 `81.5%` 概率被 LRU 驱逐出 HBM。下一轮返回时被迫把前序 `32K` 历史全部重新 Prefill 一遍，导致 **`74.2%` 的 GPU Tensor Core 算力白白浪费在重复计算历史上下文**，`P95 TTFT` 飙升至 **`2,840 ms`**，同池 Decode `P99 TPOT` 被拖慢至 `38.6 ms`（`Goodput` 仅 `62.4%`），被迫堆砌 **`32 张 H200`（`$102,400/月`）**！
   - **死胡同 B（把暂停等待中的会话死锁在 HBM3e 显存里）**：为避免重算而把 `3.91 TB` 的在途暂停会话全部钉在昂贵的 `HBM3e` 中，需要整整 **`40 张 H200`（`$128,000/月`）**，而此时 GPU 算力利用率不足 `18%`——相当于用 `$32,000/张` 的顶级算力卡充当等待 SQL 返回的内存条！
2. **破局黄金标准：采用“`FP8 KV8` 量化 + `L1 HBM3e` 热工作集（`<=1.5s`）+ `L2 Host Pinned DDR5` 零拷贝卸载（`2 TB/节点 · 216 GB/s PCIe Gen5`）+ `L3 LMCache/Mooncake RDMA 共享池`（`47.8 GB/s`）”三级 KV 生命周期架构，将 `P95 TTFT` 从 `2,840 ms` 压至 `180 ms`（提速 `15.78×`），所需 `H200` 从 `32 张` 砍至 `12 张`（省卡 `62.5%`，年省 `$76.8 万`）！**
   - 当一轮 Decode 结束进入外部工具调用或用户阅读等待时，立即通过异步 DMA 流将 `5.0 GB`（`32K FP8`）KV 块下刷至宿主机 `$6/GB` 的 **Pinned DDR5 内存池**（以及跨机 `L3 RDMA` 池），立即释放 HBM 槽位给其他正在计算的请求。
   - 当下一轮携 `1,280 Tokens` 工具返回结果到达时，通过 **逐层流水线预取（Layer-wise Pipelined DMA）** 在 **`23.1 ms`（系统级含排队 `118 ms`）** 内从 `L2/L3` 零拷贝恢复前序 `32K` KV，GPU 仅需对新增的 `1.28K` 增量做 `62 ms` Prefill，实现 **`P95 TTFT = 180 ms`、`P99 TPOT = 12.4 ms`、`Goodput = 99.4%`**！

```mermaid
flowchart LR
    TurnEnd["轮次 k 结束\n(进入 20s 工具/SQL/用户等待)"] -->|"异步零拷贝卸载 (0% 阻塞)"| L2["L2: 宿主机 Pinned DDR5\n(2 TB/节点 · 216 GB/s PCIe5)"]
    L2 <-->|"跨节点无状态共享 (47.8 GB/s)"| L3["L3: Mooncake / LMCache\nRDMA 分布式内存 + 3FS NVMe"]
    L2 -->|"轮次 k+1 到达: 逐层流水恢复 32K KV (23.1ms 纯传输 / 118ms P95)"| L1["L1: H200 HBM3e 热工作集\n仅算 1.28K 新增 Token (62ms)"]
    L1 --> Out["P95 TTFT = 180ms (快 15.78x)\n32 -> 12x H200 (省卡 62.5%)"]
```

---

## 二、灵魂拷问 Q&A（架构师多轮会话显存与带宽手算）

### Q1：如何精确手算单会话与全集群的在途 KV Cache 总量？为什么必须区分“正在 GPU 上计算的并发（Active Batch）”与“在途挂起等待的会话（Paused/In-Flight Sessions）”？

以 **Llama-3.3-70B / Qwen2.5-72B（`L=80` 层，`GQA` `H_{kv}=8` 个 KV 头，`d_h=128`）** 为例：
1. **单 Token KV 显存公式**：
   $$\text{KV}_{\text{per\_tok}} = 2 \times L \times H_{kv} \times d_h \times \text{Bytes} = 2 \times 80 \times 8 \times 128 \times B_{\text{prec}}$$
   - **`BF16`（`2 Bytes`）**：`327,680 Bytes = 320 KB/tok` $\implies$ 单条 `32,768 Tokens` 会话占 **`10.0 GB`**！
   - **`FP8 E4M3 KV8`（`1 Byte`）**：`163,840 Bytes = 160 KB/tok` $\implies$ 单条 `32,768 Tokens` 会话占 **`5.0 GB`**！
2. **根据 Little's Law 拆解“活跃计算并发 $B_{\text{compute}}$”与“工具等待挂起并发 $B_{\text{paused}}$”**：
   - 设轮次到达率 $\lambda = 40\text{ QPS}$，单轮 GPU 实际推理耗时 $T_{\text{gpu}} = 1.2\text{ s}$，外部工具/用户思考等待时间 $T_{\text{wait}} = 18.8\text{ s}$（总周期 $20\text{ s}$）：
   - **真正在 GPU 上计算的并发数**：$B_{\text{compute}} = \lambda \times T_{\text{gpu}} = 40 \times 1.2 = \mathbf{48\text{ 路}}$（仅需 $48 \times 5.0\text{ GB} = \mathbf{240\text{ GB}}$ HBM，**1.5 台 `8×H200` 即可轻松装下**！）。
   - **挂起等待工具返回的会话数**：$B_{\text{paused}} = \lambda \times T_{\text{wait}} = 40 \times 18.8 = \mathbf{752\text{ 路}}$（占 $752 \times 5.0\text{ GB} = \mathbf{3,760\text{ GB}}$）！
   - **架构师顿悟时刻**：**`94.0%` 的在途 KV Cache 属于正在等外部 API/SQL 返回的挂起会话**！把这 `3.76 TB` 移入单机自带的 `2 TB DDR5` 宿主机内存，即可瞬间省下 `20–28 张 H200`！

---

### Q2：从宿主机 DDR5（`PCIe Gen5`）或远端 RDMA（`400G RoCEv2/IB`）拉回 `5.0 GB` 的 `32K` KV Cache，为什么比重新做一次 `32K` Prefill 快 `15.78 倍`？

1. **重新计算 `32,768 Tokens` Prefill 的耗时（计算受限 Bound）**：
   $$\text{FLOPs}_{\text{re-prefill}} \approx 2 \times P_{\text{active}} \times S = 2 \times 70\times 10^9 \times 32,768 = 4.59 \times 10^{15}\text{ FLOPs (4.59 PFLOPs)}$$
   在高并发争抢与注意力二次方开销下，单次 `32K` 重算耗时高达 **`1,850–2,840 ms`**，且把整台机器的 Tensor Core 彻底堵死！
2. **从 `L2 Host Pinned DDR5` / `L3 RDMA` 恢复 `5.0 GB` `FP8 KV` 的耗时（带宽流水线）**：
   - 在 `8× H200` 节点（`TP=4` 或 `TP=8`）上，8 条 `PCIe Gen5 x16` 聚合有效 DMA 带宽达 **`216 GB/s`**（或 4 轨 `400G RDMA` 达 `180 GB/s`）：
   $$T_{\text{DMA\_pure}} = \frac{5.0\text{ GB}}{216\text{ GB/s}} = \mathbf{23.1\text{ ms}}$$
   - 配合 **逐层异步流水线（计算第 $i$ 层增量 `1,280 Tokens` 的同时，后台 DMA 预取第 $i+1$ 层的历史 KV）**，加上高并发队列开销，`P95 TTFT` 仅需 **`180 ms`**（提速 **`15.78×`**），且释放了 **`74.2% → 6.2%`** 的无效 Prefill 算力！

---

## 三、多轮 Agent KV 缓存架构选型决策矩阵

| 架构方案 | KV 精度与单会话占用 (`32K`) | 历史 KV 命中率 (`HBM + L2/L3`) | 重复 Prefill 算力浪费占比 | `P95 TTFT` | `P99 TPOT` | 双 SLA `Goodput` | 所需 `H200` 卡数与月成本 (`800` 会话) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **1. 纯 HBM 驱逐 + 每轮全量重算 (`Naive HBM-Only`)** | `BF16` (`10.0 GB`) | `18.5% + 0.0%` | `74.2%` (灾难!) | `2,840 ms` | `38.6 ms` | `62.4%` | `32× H200` (`$102,400/月`) |
| **2. 全量会话强钉 HBM3e (`Pin All in HBM`)** | `FP8` (`5.0 GB`) | `98.0% + 0.0%` | `4.5%` | `145 ms` | `11.8 ms` | `99.6%` | `40× H200` (`$128,000/月` · 显存囤卡) |
| **3. 三级 KV 卸载架构 (`FP8 KV8 + L2 DDR5 + L3 RDMA`)** | **`FP8 KV8` (`5.0 GB`)** | **`34.0% + 62.5% = 96.5%`** | **`6.2%`** | **`180 ms` (快 `15.78×`)** | **`12.4 ms`** | **`99.4%`** | **`12× H200` (`$38,400/月` · 省 `62.5%`)** |

---

## 四、生产落地核对清单（Pre-Production Checklist）

- [ ] **强制开启 `FP8 E4M3 KV Cache`（`--kv-cache-dtype fp8_e4m3`）**：将 `70B GQA` 单 Token KV 从 `320 KB` 砍半至 `160 KB`，单条 `32K` 会话从 `10.0 GB` 降至 `5.0 GB`，且对长文召回精度退化 `<0.2%`。
- [ ] **宿主机配齐 `2 TB DDR5`（24 通道满插）并划分 `60%` 为 `Pinned HugePages` 给 `vLLM LMCache / Mooncake L2` 池**：避免走 Pageable Memory 引发 CPU 页拷贝将 `PCIe Gen5` 传输砍半。
- [ ] **工具调用开始瞬间主动触发 `Pause-and-Offload` 钩子**：当 Agent 输出 `<tool_call>` 进入 `15–30s` 外部等待时，不等 LRU 被动挤出，立即异步下刷至 `L2/L3` 并释放 HBM 块。
- [ ] **AI Gateway 层启用 `Envoy GIE` 会话/前缀亲和路由（Session + Prefix Affinity）**：优先将同一会话的下一轮请求路由至持有其 `L2 DDR5` 缓存的同节点（命中 `216 GB/s` 本机通道），仅当该节点满载时由旁路节点通过 `L3 400G RDMA` 零拷贝拉取。
