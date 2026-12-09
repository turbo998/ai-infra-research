# 企业级大模型 PD 分离（Prefill-Decode Disaggregation）架构选型、跨机 KV Cache GPUDirect RDMA 带宽手算与四大推理栈（NVIDIA Dynamo / Mooncake / SGLang / vLLM V1）全景实战指南（`#890`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq.en.md`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#505`)**: **[打开 PD 分离架构、KV RDMA 带宽手算与四大引擎选型 H5 沙盘](../h5/pd-disaggregation-kv-rdma-dynamo-mooncake-890-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-sizer.html](../reports/enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-cards.html](../reports/enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [InfiniBand vs. RoCEv2 网络选型](ib-vs-ethernet-roce-selection-faq.md) · [TP/PP/DP/EP 并行与投机解码](enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-sizer-faq.md) · [三道水位线 GPU 容量估算与 PTU 换算](enterprise-gpu-capacity-sizer-three-watermarks-tpm-tps-ptu-littles-law-faq.md)

![Enterprise PD Disaggregation, KV RDMA Bandwidth & 4-Stack Selection Summary](../../assets/svg/enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq-summary.svg)

---

## 📌 核心结论速览（Executive Summary）

在企业大模型在线推理（RAG 知识问答、多轮 Agent 工作流、代码生成与长思维链推理）生产落地中，**“到底该用同池混部（Colocated Continuous Batching + Chunked Prefill），还是上预填充-解码分离（Prefill-Decode Disaggregation, PD 分离）？”** 是决定 **P99 流式吐字延迟（ITL/TPOT）、有效达标吞吐（Goodput）与集群总卡数** 的头号架构分水岭：

1. **为什么混部（Colocated）在长输入高并发下必然出现“吐字卡顿”**：Prefill 阶段是典型的**算力受限（Compute-Bound，算术强度 $>250\text{ FLOPs/Byte}$）**，单个 `16K` Prompt 的 Prefill 就会跑满整张 GPU 的 Tensor Core 长达 `180–320 ms`；而 Decode 阶段是典型的**显存带宽受限（Memory-Bandwidth-Bound，算术强度 $\approx 1\text{–}32\text{ FLOPs/Byte}$）**，每生成一个词都必须以 `<15 ms` 的节奏遍历全量权重与 KV Cache。两者混跑在同一实例中，即便开启 `Chunked Prefill`，长请求分块仍会周期性垫高 Decode 步耗并加剧 HBM KV 容量争抢，导致 `P99 ITL` 飙升至 `58.4 ms`、双 SLA 达标率（Goodput）跌至 `61.2%`。
2. **何时坚守混部 vs. 何时果断切 PD 分离（量化黄金边界）**：
   - **坚守同池混部 + Chunked Prefill**：集群规模 **`≤ 8–16 张 GPU`**、平均输入较短（**$S_{\text{in}} \le 2\text{K}$**）、或**无跨机 `100G–400G RDMA` 网络**（仅千兆/万兆 TCP）。
   - **果断启用 PD 分离**：集群规模 **`≥ 16 张 GPU`**、长输入或多轮会话（**$S_{\text{in}} \ge 4\text{K–}16\text{K}$**）、对流式丝滑度要求严苛（**$\text{P99 ITL} \le 15\text{–}20\text{ ms}$**）且具备 **`100G–400G RoCEv2 / InfiniBand GPUDirect RDMA`**。
3. **600 QPS @ 16K 输入 / 512 输出生产基准收益**：采用 **`12P + 4 Flex + 16D = 32× H200` 弹性 PD 分离 + `84%` 全局 Radix 前缀缓存 + `DeepSeek MLA FP8`（单词 KV 压降 `4.66×`）+ 逐层流水 `GPUDirect RDMA Write`（隐藏 `99.8%` 传输耗时，暴露仅 `0.42 ms`）**，相比同池混部 `88× H200`，将 **`P99 ITL` 从 `58.4 ms` 压至 `12.2 ms`（提速 `4.79×`）**、**`Goodput` 从 `61.2%` 拉升至 `99.6%`**，总卡数从 `88` 张直降至 **`32× H200`（省卡 `-63.6%`，3 年净省 `$403.2万`）**。

| 核心评估指标（`600 QPS` · `16K In / 512 Out` · `SLA: TTFT ≤ 500ms, ITL ≤ 18ms`） | ⛔ 方案 A：同池混部 + Chunked Prefill（`GQA-8 FP8`） | ⚠️ 方案 B：静态 `1P:1D` 分离 + 整块同步拷贝 | ✅ 方案 C（推荐）：弹性 `Flex-PD (12P+4Flex+16D)` + `MLA FP8` + 逐层 `NIXL/Mooncake RDMA` | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **首字延迟 `P99 TTFT`** | `1,480.0 ms`（排队与分块互相拖累） | `460.0 ms`（整块 KV 传完才启动 Decode） | **`315.0 ms`（`84%` 全局前缀命中 + 逐层重叠）** | **首字响应提速 `4.70×`** |
| **逐词流式间隔 `P99 ITL`** | `58.4 ms`（Prefill 分块周期性穿插干扰） | `15.8 ms` | **`12.2 ms`（Decode 池纯享 `4.8 TB/s` HBM3e 带宽）** | **流式吐字丝滑度提升 `4.79×`** |
| **跨节点 KV RDMA 峰值带宽** | `0 GB/s`（机内共池，但算力/显存互锁） | `786.4 GB/s`（未开前缀与 MLA，网卡拥塞） | **`54.0 GB/s`（`84%` 增量传输 + `MLA FP8`，仅占 `13.5%` 线速）** | **跨机 KV 网络流量削减 `-93.1%`** |
| **双 SLA 有效吞吐率 `Goodput`** | `61.2%`（大量请求超时作废） | `89.4%`（昼夜流量翻转时单侧饥饿/OOM） | **`99.6%`（`2.2s` 角色热切 + `85%` Decode KV 反压门禁）** | **`+38.4 pts` 达标率，`0.0%` 交接丢单** |
| **所需 GPU 规模与 3 年总 TCO** | `88× H200`（**`$6.34M`**） | `56× H200`（`$4.03M`） | **`32× H200`（`$2.30M`，单百万达标词 `$0.024/1M`）** | **节省 `56` 张 H200（`-63.6%`，3 年净省 `$4.03M`）** |

---

## Q1：为什么 Prefill 与 Decode 混跑会打架？什么时候用混部，什么时候必须上 PD 分离？

### 一、物理机理：算力屋顶（Compute-Bound）与访存带宽屋顶（Memory-Bound）的本质冲突

在 Roofline 模型（算力屋顶模型）下，大模型推理的两个阶段处于完全相反的硬件瓶颈区：

| 对比维度 | Prefill（预填充阶段：处理输入 Prompt） | Decode（解码阶段：逐个生成输出 Token） | 同池混部（Colocated）引发的工程冲突 |
| :--- | :--- | :--- | :--- |
| **核心计算特征** | 矩阵乘矩阵（**GEMM**），并行处理数千至数万输入词 | 矩阵乘向量（**GEMV**），每步每请求仅处理 `1` 个新词 | Prefill 追求**大Chunk打满算力**，Decode 追求**极小Batch保低延迟** |
| **算术强度（Arithmetic Intensity）** | **$250\text{–}1,000+\text{ FLOPs/Byte}$**（高于 H200 平衡点 `412 FLOPs/Byte`） | **$1\text{–}32\text{ FLOPs/Byte}$**（远低于平衡点，纯卡在 HBM 带宽） | 同一张 GPU 无法同时最大化 TFLOPS 利用率与最小化步间延迟 |
| **最优并行策略** | **机内高张量并行（`TP=8`）+ 序列并行（`USP`）**，合力切碎大矩阵 | **低张量并行（`TP=2/4`）或 MoE `Attention-DP × Expert-EP`**，减少通信同步 | 混部被迫用同一套 `TP` 切分，顾此失彼 |
| **最优硬件 SKU** | **算力密集型**（如存量 `H100 80GB`、`B200`） | **大显存 + 高带宽型**（如 `H200 141GB @ 4.8TB/s`、`MI325X 256GB`） | 混部迫使所有节点都按最高规格采购，浪费 CapEx |

### 二、架构师选型决策树（Colocated vs. PD Disaggregation）

```mermaid
flowchart TD
    Start["企业大模型在线推理架构选型"] --> Scale{"集群规模与跨机网络条件?"}
    Scale -->|"≤ 8–16 GPU 或 无 100G+ RDMA 网络"| Colo["首选：同池混部 + Chunked Prefill<br/>• 零跨机 KV 传输开销，架构最简单<br/>• 设置 max_num_batched_tokens = 2048~4096"]
    Scale -->|"≥ 16 GPU 且具备 100G–400G RoCEv2 / IB RDMA"| Workload{"业务上下文长度与延迟 SLA?"}
    Workload -->|"短输入 (S_in ≤ 2K) 或 离线异步批处理"| Colo
    Workload -->|"长输入 RAG / 多轮 Agent (S_in ≥ 4K–16K)<br/>且要求 P99 ITL ≤ 15–20ms"| PD["首选：弹性 PD 分离 (Flex-PD)<br/>• Prefill 池专攻高 TFLOPS 首字吞吐<br/>• Decode 池专保 <15ms 稳定 TPOT 与海量 KV 并发<br/>• 逐层 GPUDirect RDMA 隐藏 99.8% KV 交接"]
```

---

## Q2：PD 分离跨节点传输 KV Cache 会不会撑爆网卡？如何手算单词 KV 体积与 RDMA 带宽？

许多架构师担心：“把 Prefill 算好的几十 GB KV Cache 通过网络传给 Decode 节点，网络延迟会不会比省下来的计算时间还长？”——**只要算清以下三步公式，就能用架构手段把跨机 KV 流量砍掉 `93%+`，并将暴露传输延迟压到 `<0.5 ms`！**

### 第一步：手算单 Token KV Cache 显存字节数（`MHA` vs. `GQA-8` vs. `DeepSeek MLA`）

对于包含 $L$ 层 Transformer 的模型，每个 Token 的 KV Cache 大小公式为：

$$\text{KV}_{\text{bytes/tok}} = 2 \times L \times H_{kv} \times d_h \times b_{\text{kv}} \quad \text{（标准 MHA / GQA）}$$

$$\text{KV}_{\text{MLA, bytes/tok}} = L \times \left(d_c + d_r\right) \times b_{\text{kv}} \quad \text{（DeepSeek MLA 潜向量压缩）}$$

以主流 `70B–80B Dense (L=80, d_h=128)` 与 `DeepSeek-V3/R1 671B MoE (L=61, d_c=512, d_r=64)` 在 **FP8 KV（$b_{\text{kv}} = 1\text{ Byte}$）** 下手算对比：

| 注意力架构 | 参数代入与手算过程（`FP8 KV = 1 Byte`） | 单 Token KV 大小 | `16,384` Token 单请求 KV 体积 | 相比 `GQA-8` 压缩比 |
| :--- | :--- | :--- | :--- | :--- |
| **标准 MHA（$H_{kv}=64$）** | $2 \times 80 \times 64 \times 128 \times 1\text{ B}$ | **`1,310.72 KB/tok`**（`1.25 MiB`） | `21.47 GB`（`20.0 GiB`） | `0.125×`（膨胀 `8×`） |
| **标准 GQA-8（$H_{kv}=8$）** | $2 \times 80 \times 8 \times 128 \times 1\text{ B}$ | **`163.84 KB/tok`**（`160 KiB`） | **`2.684 GB`**（`2.50 GiB`） | `1.00×`（基准） |
| **DeepSeek MLA（$d_c+d_r=576$）** | $61 \times (512 + 64) \times 1\text{ B}$ | **`35.14 KB/tok`**（`34.31 KiB`） | **`0.576 GB`**（`0.536 GiB`） | **省 `4.66×`（`-78.6%`）** |

### 第二步：手算集群级跨节点 KV Cache RDMA 传输带宽（$BW_{\text{KV}}$）

开启全局前缀缓存（Prefix Cache 命中率 $r_{\text{hit}}$）后，已命中的共享前缀块可直接从 Decode 池本地/二级缓存命中或免重传，**跨网只需传输增量未命中部分 $(1 - r_{\text{hit}})$**：

$$BW_{\text{KV}} = \text{QPS} \times S_{\text{in}} \times \left(1 - r_{\text{hit}}\right) \times \text{KV}_{\text{bytes/tok}}$$

代入 `600 QPS`、$S_{\text{in}} = 16,384$：
- **未优化基线（`GQA-8 BF16 327.68 KB/tok` + 无前缀缓存 $r_{\text{hit}}=0$）**：
  $$BW_{\text{KV, naive}} = 600 \times 16,384 \times 1.0 \times 327.68\text{ KB} = \mathbf{3,221.2\text{ GB/s}} \quad \text{（直接打爆网卡！）}$$
- **生产优化（`MLA FP8 35.14 KB/tok` + `84%` 全局 Radix 前缀命中）**：
  $$BW_{\text{KV, opt}} = 600 \times 16,384 \times (1 - 0.84) \times 35.14\text{ KB} = \mathbf{55.27\text{ GB/s}} \quad \text{（分摊至 12 张 Prefill 卡仅 } \mathbf{4.61\text{ GB/s/GPU}}\text{，不到单张 400G RoCEv2 网卡 50 GB/s 线速的 10%！）}$$

### 第三步：逐层流水线重叠（Layer-wise Pipelined RDMA Write）为何能将传输耗时隐藏 `99.8%`？

```mermaid
sequenceDiagram
    participant GW as KV-Aware Router (Envoy GIE / Dynamo)
    participant P as Prefill 实例 (Compute-Dense)
    participant NIC as 400G RoCEv2 / IB GPUDirect RDMA
    participant D as Decode 实例 (Bandwidth-Dense)

    GW->>D: 1. 预检 Decode HBM KV 水位 (<85%) 并预分配 Paged KV 块地址
    GW->>P: 2. 路由请求至最高 Prefix 命中率的 Prefill 节点
    loop 第 l = 1 .. L-1 层前向计算与异步 RDMA 重叠
        P->>P: 计算第 l 层 Attention & MoE/FFN 生成 KV_l
        P--)NIC: 异步发起单边 GPUDirect RDMA Write (传输 KV_{l-1}，零 CPU 介入)
        NIC--)D: BAR1 P2P 直写目标 Decode GPU HBM 页表
    end
    P->>NIC: 3. 仅最后一层 KV_L 暴露网络传输 (0.42 ms)
    D->>GW: 4. 立即启动首词 Decode 流式输出 (P99 ITL = 12.2 ms)
```

- 如果等全部 $L=61$ 层算完再一次性同步传输 `92.1 MB` 增量 KV，在 `45 GB/s` 有效单卡 RDMA 带宽下需额外等待 $92.1 / 45,000 = \mathbf{2.05\text{ ms}}$（无缓存 `2.68 GB` 则需 **`59.6 ms`**）；
- 采用 **逐层异步单边 `GPUDirect RDMA Write`**，第 $1 \sim 60$ 层的 KV 传输 100% 隐藏在下一层 Transformer 前向计算（每层 `~4.8 ms`）背后，**端到端唯一暴露在关键路径上的只有最后 1 层（$1/61$）的传输耗时：`0.42 ms`（隐藏率高达 `99.8%`）**！

---

## Q3：早高峰是“长文输入短回答”，晚间变成“短提问长思维链（CoT）”，固定 `P:D` 配比怎么防饥饿与 OOM？

生产集群最常见的翻车事故是：**按日间 `16K RAG` 静态锁死 `3P:1D`（如 `24P:8D`），到了夜间用户大量发起 DeepSeek-R1 / o3 长思维链推理（$S_{\text{in}}=2\text{K}, S_{\text{out}}=4,096$），Prefill 池大量空转，而 Decode 池 `8` 张卡瞬间被长序列 KV 撑爆，触发交接 OOM 丢单！**

### 两大生产级解法：`Flex-PD` 秒级角色热切 + `85%` Decode KV 反压门禁

1. **`12P + 4 Flex + 16D` 零重启角色热切换（Weight-Resident Role Flip in `2.2s`）**
   - 预留 `15%–25%` 节点作为 **Flex 弹性双模池**。由于 Prefill 与 Decode 节点加载的是**完全相同的模型权重**，当监控发现 Decode 池 KV 水位 $>80\%$ 或队列积压时，控制面（Dynamo Planner / Mooncake Conductor）只需下发元数据指令，在 **`2.2 秒`** 内将 Flex 节点的 CUDA Graph 与批调度器从 Prefill 模式切换为 Decode 模式（日间 `16P:16D`，夜间长 CoT 自动切为 `12P:20D`），全程**零权重重载、零容器重启**。
2. **`85%` Decode HBM KV 预授权反压门禁（Pre-Admission KV Lease Gate）**
   - 严禁 Prefill 节点“盲算完再推 KV”！每次 Prefill 启动前，网关必须先向目标 Decode 节点申请 **KV 租约（KV Lease，预留 $S_{\text{in}} + E[S_{\text{out}}]$ 块槽位）**。一旦 Decode 池已用 + 预留 KV 达到 **`85%` 水线**，网关立即在入口层排队或唤醒 Flex 节点，确保 **跨机 KV 交接 OOM 丢单率绝对为 `0.0%`**。

---

## Q4：NVIDIA Dynamo、Mooncake、SGLang 与 vLLM V1 四大开源 PD 分离栈该如何选型？

| 评估维度 | **NVIDIA Dynamo (`NIXL`)** | **Mooncake (`Transfer Engine`)** | **SGLang (`Disaggregated PD + Mooncake`)** | **vLLM V1 (`NixlConnector / LMCache`)** |
| :--- | :--- | :--- | :--- | :--- |
| **核心架构定位** | NVIDIA 官方数据中心级分布式推理编排层（支持 vLLM/SGLang/TRT-LLM 后端） | 月之暗面（Kimi）开源的以 KVCache 为中心（KVCache-Centric）分布式存储与传输底座 | 原生 `RadixAttention` 前缀树 + `DeepEP` MoE + 轻量级 PD 分离运行时 | 社区生态最广的标准化推理引擎（V1 架构重构调度器与零开销前缀缓存） |
| **跨节点 KV 传输层** | **`NIXL`（NVIDIA Inference Xfer Library）**：统一抽象 NVLink、IBGDA、RoCEv2、GDS 存储 | **`Mooncake Transfer Engine`**：支持多网卡拓扑感知、自动聚合多轨 RDMA 与 Host DRAM 池 | 原生集成 **`Mooncake Transfer Engine` / `NIXL`**，支持逐层异步非阻塞传输 | 通过 **`KVConnector`（`NixlConnector` / `LMCacheConnector`）** 插件化对接 |
| **动态 `P:D` 弹性与路由** | **极强**：内置 **Dynamo Planner**（基于 SLA 自动弹性扩缩 P/D 角色）+ 全局 KV 感知 Router | **极强**：内置 **Conductor** 全局前缀匹配与分布式 DRAM/SSD KV 池调度 | **强**：配套 **SGLang Router**（一致性哈希 + Cache-Aware 负载路由） | **中等偏强**：配合 **K8s Gateway API Inference Extension (`GIE`) / `llm-d`** 实现 |
| **异构 GPU 混搭支持** | 原生支持跨并行度（如 `H100 TP=4 Prefill` → `H200 TP=8 Decode`）非对称页表重映射 | 原生支持异构网卡与多级内存池（HBM ↔ Host Pinned DRAM ↔ RDMA NVMe） | 支持 Prefill/Decode 独立配置不同 `TP/EP` 与 `CUDA Graph` Batch 上限 | 支持独立 Prefill/Decode 实例组，跨 `TP` 需配合 NIXL/LMCache 转换 |
| **最佳适用场景（SA 推荐）** | **首选：中大型 NVIDIA 同构/跨代集群（H100/H200/B200）**，需全自动 SLA 弹性扩缩与企业级运维 | **首选：超长上下文（`128K–1M`）、多轮重度 Agent**，需将几十 TB Host DRAM 聚合成全局 KV 池 | **首选：DeepSeek-V3/R1 671B / Qwen3 MoE**、高共享前缀（`>70%`）与极致低延迟生产环境 | **首选：多模型标准化底座（含 AMD MI300X/MI325X 异构兼容）** 与 K8s 云原生团队 |

---

## ✅ 生产落地核对清单（SA Production Readiness Checklist）

- [ ] **准入门槛核查**：确认集群规模 `≥ 16 GPU` 且节点间具备 **`100G–400G RoCEv2 / InfiniBand`**，提前跑 `perftest (ib_write_bw -d mlx5_0)` 验证 GPUDirect RDMA 单卡单向吞吐 `≥ 45 GB/s`（400G 网卡）且 BIOS 已关闭 **`PCIe ACS`**；
- [ ] **开启逐层异步 KV 传输**：在 SGLang / vLLM / Dynamo 中开启 `layerwise_kv_transfer=True`，严禁使用等待全层算完再同步阻塞发送的旧版连接器；
- [ ] **强制配置 Decode `85%` KV 租约反压**：在网关/Router 层启用 Decode 显存预留锁（KV Lease），杜绝 Prefill 算完后 Decode 无空闲页表导致的整单作废；
- [ ] **部署 `15%–25%` Flex 弹性双模节点**：应对日间长文 RAG 与夜间长 CoT 的流量潮汐切换，实现 `<3 秒` 零重启 P/D 角色翻转。
