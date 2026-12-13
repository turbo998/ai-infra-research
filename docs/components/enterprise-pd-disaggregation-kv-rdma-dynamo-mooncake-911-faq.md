# 企业级大模型 PD 分离（`Prefill-Decode Disaggregation`）vs. 共池混部（`Colocated + Chunked Prefill`）边界判定、跨机 KV Cache RDMA 带宽手算与四大引擎（`NVIDIA Dynamo` / `Mooncake` / `vLLM V1` / `SGLang`）选型精算指南（`#911`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-faq.en.md`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#526`)**: **[打开 PD 分离 vs. 混部边界、跨机 KV 带宽手算与 Dynamo/Mooncake 交互沙盘 H5](../h5/pd-disaggregation-kv-rdma-dynamo-mooncake-911-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-sizer.html](../reports/enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-cards.html](../reports/enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [PD 分离与 KV 卸载基础 (`pd-disaggregation-kv-offload-selection-faq.md`)](pd-disaggregation-kv-offload-selection-faq.md) · [异构 GPU PD 混搭 (`#842`)](enterprise-heterogeneous-gpu-pd-disaggregation-h100-b200-prefill-h200-decode-sizer-faq.md) · [6 册 H5 精学馆第 4 册](../h5-academy/04-pd-disaggregation.html)

![Enterprise PD Disaggregation vs Colocated Chunked Prefill & KV RDMA Sizer Summary](../../assets/svg/enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟读懂结论）

在规划企业级大模型推理集群时，架构师最常被业务方追问的问题是：**“为什么我们的 70B/671B 集群平均 GPU 利用率才 45%，但一旦遇到长文档 RAG 或多轮 Agent 请求，正在流式打字的用户就会频繁卡顿 0.1–0.5 秒？”**

根因在于大模型推理的两个阶段在物理硬件上天生水火不容：
- **预填充阶段（`Prefill`）是典型的计算受限（`Compute-Bound`）**：一次性并行处理几千到几万个输入 Token，算术强度（Arithmetic Intensity）高达 **`250–600 FLOPs/Byte`**，直接把 GPU 的 Tensor Core 算力吃满；
- **解码阶段（`Decode`）是典型的显存带宽受限（`Memory-Bandwidth-Bound`）**：每次只自回归生成 `1` 个 Token，却必须把整份模型权重和所有在途请求的 KV Cache 从 HBM 显存完整读一遍，算术强度仅有 **`1–32 FLOPs/Byte`**，瓶颈完全卡在 HBM 带宽（如 H200 的 `4.8 TB/s`）。

1. **共池混部（`Colocated`）为什么在长输入高并发下必然翻车？**
   - 当 Prefill 与 Decode 跑在同一张 GPU 上（Continuous Batching）时，每当插入一个 `16K` 长输入请求，该步迭代耗时就会从正常的 `11.5 ms` 暴涨到 **`132.0 ms`**，导致同批次正在逐字输出的几十个用户全部被“陪绑罚站”（即 **`P99 ITL` 尾延迟爆炸**），有效达标吞吐（`Goodput @ P99 TTFT <= 800ms & P99 ITL <= 18ms`）跌至 **`42.5%`**；
   - 即便开启 **`Chunked Prefill`（分块预填充，如 `chunk_size=2048`）**，长输入仍会把单步迭代拉长至 **`38.5 ms`**（超标 `2.1×`），且把长请求的 `TTFT` 切碎拉长。
2. **PD 分离（`Prefill-Decode Disaggregation`）的黄金适用边界**：
   - **何时坚持用共池 + Chunked Prefill**：集群规模 **`<= 16 张 GPU`**、平均输入较短（`< 2,048 Tokens`）、机房仅有 `25G/100G TCP` 网络而无 RDMA、或离线批处理任务；
   - **何时必须上 PD 分离**：集群规模 **`>= 16 张 GPU`**、长输入场景（`Input >= 4,096 Tokens`，如企业 RAG、代码仓分析、多轮 Agent）、具备 **`100G–400G RoCEv2 / InfiniBand RDMA`**，且要求严格的流式丝滑体验（`P99 ITL <= 15–18 ms`）。
3. **跨节点 KV Cache 传输带宽 30 秒手算公式与量化收益（`400 QPS @ 16K in / 512 out, Llama-3.3-70B FP8`）**：
   - 配合 **`NVIDIA Dynamo / Mooncake` 的 KV 感知前缀路由（`75%` Prefix Cache 命中率）**，单请求跨机增量传输的 KV Cache 从全量 `2.62 GB` 压降至 **`0.655 GB`**，通过 `400GbE GPUDirect RDMA Write` 仅耗时 **`14.6 ms`**（单 Prefill 网卡负载仅 `21.8 GB/s`，占 `400G` 线速的 `48.5%`）；
   - 将 **`P99 ITL` 从 `132.0 ms` 压至 `11.8 ms`（提速 `11.19×`）**，`Goodput` 从 `42.5%` 推升至 **`99.6%`**，总 GPU 规模从 `80× H200`（`$5.76M`）压缩至 **`12P + 20D = 32 张 GPU`（`$2.30M`，削减 `-60.0%`，3 年净省 `$3.46M`）**！

| 核心架构指标（`400 QPS @ 16K in / 512 out` · `70B FP8`） | ⛔ 共池混部（`Colocated Continuous Batching`） | ⚠️ 共池 + 分块预填充（`Chunked Prefill = 2048`） | ✅ **PD 分离（`12P + 20D = 32 GPUs`）+ `Dynamo/Mooncake RDMA`** | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **逐词间隔尾延迟 `P99 ITL`（SLA `<= 18ms`）** | `132.0 ms`（长 Prompt 严重阻塞 Decode） | `38.5 ms`（搭载 Prefill 块仍超标 `2.1×`） | **`11.8 ms`（Decode 池纯享 `4.8 TB/s` HBM 带宽）** | **尾延迟压缩 `11.19×`，彻底根治流式卡顿** |
| **首字尾延迟 `P99 TTFT`（SLA `<= 800ms`）** | `1,480.0 ms`（排队等 Decode 批次） | `620.0 ms`（分 8 个 Chunk 串行执行） | **`340.0 ms`（含 `14.6 ms` 400G RDMA KV 传输）** | **首字响应提速 `4.35×`** |
| **SLA 达标有效吞吐率（`Goodput %`）** | `42.5%` | `76.4%` | **`99.6%`（`+57.1 pts`）** | **消除无效算力空转与超配** |
| **单请求跨机 KV 传输体积 / 网卡负载** | `0 GB`（同机共池） | `0 GB`（同机共池） | **`0.655 GB/req`（`75%` 前缀命中）· `21.8 GB/s/NIC`** | **单轨 `400G RoCEv2` 轻松承载（利用率 `48.5%`）** |
| **满足 SLA 所需 GPU 卡数与 3 年 TCO** | `80× H200`（`$5.76M`） | `56× H200`（`$4.03M`） | **`32 GPUs`（`12P + 20D`，`$2.30M`）** | **省卡 `-60.0%`（少买 `48` 张卡），3 年净省 `$3.46M`** |

---

## ❓ 二、架构师灵魂拷问（Q&A · 10 分钟吃透原理与算例）

### Q1：为什么开启了 `Chunked Prefill`（分块预填充），在长文本高并发下依然保不住 `P99 ITL`？
- **物理机理**：`Chunked Prefill` 的思路是将一个 `16,384` Token 的长 Prompt 切成 8 个 `2,048` Token 的小块，顺风车夹带在每一步 Decode Batch 中一起执行。
- **为什么还是会卡顿**：
  1. **算力与带宽双重挤压**：在 H200 上，纯跑 `64` 并发的 Decode 只需 **`11.5 ms`**；一旦顺风车夹带 `2,048` 个 Prefill Token，这 `2,048` 个 Token 不仅要执行高密度矩阵乘，还要在 Attention 层读取前面已生成的数万个历史 KV Cache，导致该步迭代耗时直接拉长到 **`35–42 ms`**（是纯 Decode 的 `3.3×`）；
  2. **长 Prompt 的 TTFT 反被拉长**：原本专职 Prefill 节点可以一口气并行跑完 `16K` Token（约 `210 ms`），切成 8 块跟 Decode 混跑后，每块都要等 Decode 步，反而把 `P99 TTFT` 拖慢到 `620 ms`。
- **架构定论**：`Chunked Prefill` 是 **`<= 16` 卡小集群的优秀折中方案**，但在中大型生产集群（`>= 16` 卡）且要求 `P99 ITL <= 18 ms` 时，唯有 **物理隔离 Prefill 池与 Decode 池（PD 分离）** 才能让 Decode 池 100% 稳定在 `11.8 ms/tok`。

### Q2：PD 分离每次都要把 Prefill 算好的 KV Cache 传给 Decode 节点，会不会把网卡打爆？如何用公式手算所需的网络带宽？
这是架构师在评审会上必算的一道题。只需 **3 步公式** 即可精确算出网卡水位：

1. **第 1 步：算单 Token 的 KV Cache 字节数（区分 `GQA` 与 `DeepSeek MLA`）**：
   $$\text{BytesPerToken}_{\text{GQA}} = 2 \ (\text{K和V}) \times L_{\text{layers}} \times H_{\text{kv}} \times d_{\text{head}} \times \text{Bytes}_{\text{dtype}}$$
   - **以 `Llama-3.3-70B (GQA-8, FP8 KV)` 为例**：$L=80,\ H_{\text{kv}}=8,\ d_{\text{head}}=128,\ \text{FP8}=1\text{ Byte}$：
     $$\text{BytesPerToken}_{70\text{B}} = 2 \times 80 \times 8 \times 128 \times 1 = 163,840\text{ Bytes} \approx \mathbf{160\text{ KiB/tok}}\ (0.16384\text{ MB/tok})$$
   - **以 `DeepSeek-V3/R1 671B (MLA, FP8 KV)` 为例**：MLA 将键值压缩为 `512` 维潜在向量 + `64` 维 RoPE（共 `576` 字节/层），$L=61$：
     $$\text{BytesPerToken}_{\text{MLA}} = 61 \times 576 \times 1 = 35,136\text{ Bytes} \approx \mathbf{34.3\text{ KiB/tok}}\ (\text{比 70B GQA 小 } \mathbf{4.66\times}\text{！})$$

2. **第 2 步：算单请求实际需要跨网传输的增量 KV 体积 $\text{KV}_{\text{transfer}}$**：
   $$\text{KV}_{\text{transfer}} = S_{\text{in}} \times \text{BytesPerToken} \times (1 - r_{\text{hit}})$$
   - 若 `16,384` Token 全部硬传（无前缀缓存，$r_{\text{hit}}=0$）：`70B` 单次需传 **`2.684 GB`（`2.50 GiB`）**；
   - **关键破局点**：开启 **`Dynamo / Mooncake` 全局 KV 感知路由（Prefix Cache 命中率 $r_{\text{hit}} = 75\%$）** 后，已命中的 `12,288` Token 直接复用远端/本地池，每次仅需传输新增的 `4,096` Token 增量 KV，单请求传输量骤降至 **`0.671 GB`（`0.625 GiB`）**！若是 `DeepSeek MLA`，单次增量传输仅需 **`0.144 GB`**！

3. **第 3 步：算集群总 RDMA 带宽与单卡 NIC 利用率**：
   $$BW_{\text{total}} = \text{QPS} \times \text{KV}_{\text{transfer}}, \quad BW_{\text{per\_P\_NIC}} = \frac{BW_{\text{total}}}{N_{\text{Prefill\_GPUs}}}$$
   - 在 `400 QPS` 下，集群总 KV 传输带宽为 $400 \times 0.655\text{ GB} = \mathbf{262.1\text{ GB/s}}$；
   - 分摊到 `12` 张 Prefill GPU（每卡配 1 张 `400GbE RoCEv2 / NDR IB` 网卡，实测有效 RDMA 带宽 $\approx 45\text{ GB/s}$）：
     $$BW_{\text{per\_P\_NIC}} = \frac{262.1\text{ GB/s}}{12} = \mathbf{21.8\text{ GB/s/NIC}} \ (\text{网卡水位仅 } \mathbf{48.5\%}\text{，单次传输耗时 } \mathbf{14.6\text{ ms}}\text{！})$$
   - **反面警示**：如果机房只有 `25GbE TCP`（仅 `2.5 GB/s`），传 `0.655 GB` 要卡顿 `262 ms` 且瞬间打满网卡，此时**严禁强开跨机 PD 分离**！

### Q3：Prefill 卡数与 Decode 卡数的最佳配比（`P:D Ratio`）怎么定？白天跑长文档 RAG、晚上跑长思维链 CoT 比例反转怎么办？
- **静态配比手算公式**：
  $$N_P = \left\lceil \frac{\text{QPS} \times S_{\text{in}} \times (1 - r_{\text{hit}})}{\text{TPS}_{\text{Prefill\_per\_GPU}}} \right\rceil, \quad N_D = \left\lceil \max\left( \frac{B_{\text{active}} \times S_{\text{seq}} \times \text{BytesPerTok}}{\text{VRAM}_{\text{KV\_avail}}}, \ \frac{\text{QPS} \times S_{\text{out}}}{\text{TPS}_{\text{Decode\_per\_GPU}}} \right) \right\rceil$$
  - **日间长输入 RAG 型（`16K in : 512 out`）**：Prefill 算力重，配比通常为 **`3P : 5D`（如 `12P : 20D`）** 或 **`5P : 3D`**（当缓存命中率低时）；
  - **夜间深度推理 CoT 型（`2K in : 4,096 out`）**：Decode 停留时间长（Little's Law 下在途并发 $B_{\text{active}}$ 翻 6 倍），配比反转为 **`1P : 4D`（如 `6P : 26D`）**。
- **生产弹性解法（`25% Flex 双模弹性池`）**：
  - 采用 **`NVIDIA Dynamo` 或 `SGLang PD Router`**，将集群中 `25%` 的节点设为 **Flex 弹性角色**（模型权重常驻显存不变，通过队列水位在 `< 2 秒` 内动态将实例从 Prefill 池划归 Decode 池，无需重新加载 `70 GB` 权重）。

---

## 🏗️ 三、PD 分离零拷贝数据面与架构流向图（Architecture Diagram）

```mermaid
flowchart TB
    Client["企业客户端 / Agent 请求<br/>400 QPS · 16K Input / 512 Output"] --> Router["KV 感知智能路由网关<br/>(NVIDIA Dynamo Router / Mooncake Conductor)<br/>前缀哈希匹配 Hit = 75% · 动态 P:D 负载水位感知"]

    subgraph PrefillPool["专职 Prefill 算力池 (12× GPUs · TP=4 · Compute-Bound)"]
        PNode["Prefill 引擎实例 (vLLM V1 / SGLang / TRT-LLM)<br/>仅计算 25% 新增 Token (4,096 tok) · Tensor Core 算力打满"]
        L2Pool["Mooncake / NIXL 分布式 Pinned DRAM KV 缓存池<br/>命中 75% 历史前缀块 (12,288 tok)"]
        L2Pool -.->|"PCIe Gen5 / RDMA 零拷贝拉取"| PNode
    end

    subgraph Fabric["400GbE RoCEv2 / InfiniBand NDR 无损 RDMA 网络"]
        NIXL["NIXL / Mooncake 异步层间 KV 传输引擎<br/>GPUDirect RDMA Write (绕过 CPU 内存拷贝)<br/>每层 Prefill 算完立即流水线推送 · 增量 0.655 GB 仅需 14.6 ms"]
    end

    subgraph DecodePool["专职 Decode 带宽池 (20× H200 GPUs · TP=4 · Memory-Bandwidth-Bound)"]
        DNode["Decode 引擎实例 (纯享 4.8 TB/s HBM3e 带宽)<br/>零 Prefill 插队干扰 · CUDA Graph 常驻锁定<br/>P99 ITL = 11.8 ms (提速 11.19×) · Goodput = 99.6%"]
    end

    Router -->|"1. 路由至具有最高前缀命中的 Prefill 节点"| PNode
    PNode -->|"2. Layer-by-Layer 异步 RDMA Write"| NIXL
    NIXL -->|"3. 直接写入目标 Decode 卡 HBM 分页块"| DNode
    DNode -->|"4. 丝滑 SSE 流式返回 Token"| Client
```

---

## ⚖️ 四、四大主流 PD 分离与推理栈选型对比矩阵（Decision Matrix）

| 评估维度 | **NVIDIA Dynamo (`NIXL`)** | **Mooncake (`KVCache-Centric`)** | **SGLang (`Disaggregated + Radix`)** | **vLLM V1 (`Disaggregated Connector`)** |
| :--- | :--- | :--- | :--- | :--- |
| **核心架构定位** | NVIDIA 官方开源全栈分布式推理控制面 + **NIXL** 统一传输层（支持 HBM/DRAM/SSD/RDMA） | 以分布式 **KV Cache 池（Pinned DRAM + RDMA）** 为中心的 PD 分离架构（Kimi 同源开源并入 vLLM/SGLang） | 原生集成 **RadixAttention 前缀树路由** + Mooncake/NIXL 后端的轻量高性能 PD 引擎 | 通用模型生态最广，通过 `KVConnector` 插件支持 NIXL / LMCache / Mooncake 跨节点传输 |
| **跨节点 KV 传输协议** | **NIXL（UCX / GPUDirect RDMA / NVLink / GDS）**，支持异构 TP 形状自动重切分 | **Mooncake Transfer Engine（多网卡聚合 RDMA Write + TCP 降级）**，支持零拷贝 DRAM 池 | **Mooncake / NIXL 双后端原生集成**，支持逐层（Layer-wise）边算边传隐藏延迟 | **PyNccl / Mooncake / LMCache Connector**，标准统一接口 |
| **异构 GPU 混搭支持（如 `H100 Prefill + H200 Decode`）** | **⭐⭐⭐⭐⭐ 原生强项**（NIXL 自动处理跨代不同 TP 切分与块布局转换） | **⭐⭐⭐⭐⭐ 极佳**（以标准 Pinned DRAM / RDMA KV 池解耦两端） | **⭐⭐⭐⭐ 优秀**（推荐同 TP 度下的 H100 P + H200 D 混搭） | **⭐⭐⭐⭐ 优秀**（社区标准方案） |
| **架构师首选适用场景** | **中大型 NVIDIA 集群（H100/H200/B200/NVL72）、需要动态弹性 P:D 扩缩容与异构混搭的企业** | **超长上下文（`32K–1M`）、高前缀复用多轮对话/RAG、需要 TB 级分布式 DRAM KV 池的场景** | **DeepSeek 671B MoE（`MLA + DeepEP`）、重度多轮 Agent、追求极致吞吐与低延迟的生产集群** | **多模型标准化 MaaS 底座、需要兼顾 NVIDIA/AMD 异构硬件与 Kubernetes 标准编排的团队** |

---

## ✅ 五、生产落地核对清单（SA Pre-Production Checklist）

- [ ] **先过“16 卡与 RDMA 门禁”再定架构**：集群 `< 16` 卡或无 `100G+ RDMA` 时，老老实实开启 **`vLLM V1 / SGLang` 共池 + `Chunked Prefill (2048)`**；`>= 16` 卡且 `Input >= 4K` 时全面启用 **PD 分离**；
- [ ] **强制开启逐层流水线传输（`Layer-wise Pipelined KV Transfer`）**：第 $l$ 层 Prefill 刚算完就立即通过 GPUDirect RDMA 异步发送第 $l$ 层的 KV，与第 $l+1$ 层计算重叠，将 `14.6 ms` 传输耗时隐藏 `70%+`；
- [ ] **网关必须配套 KV 感知粘性路由（`KV-Aware Prefix Router`）**：禁止使用盲目轮询（Round-Robin），确保同一知识库/系统提示词命中 `70%–85%` Prefix Cache，将跨机 RDMA 流量削减 `4×`；
- [ ] **异构利旧黄金法则**：把存量 80GB 显存但算力同样高达 `1,979 TFLOPS` 的 **`H100` 划为专职 Prefill 池**，把珍贵的 `141GB / 4.8 TB/s` **`H200` 100% 留给专职 Decode 池**；
- [ ] **配置 `20%–25%` 弹性双模节点（Flex Nodes）**：应对白班长文档 RAG（重 Prefill）与夜班深度推理/批处理（重 Decode）的潮汐比例切换。
