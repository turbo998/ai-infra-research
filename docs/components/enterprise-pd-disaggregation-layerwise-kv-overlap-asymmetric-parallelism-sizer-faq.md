# 企业级大模型 `PD 分离` 逐层 `KV Cache` 流式传输重叠（`Layer-Wise RDMA Overlap`）、非对称并行切分（`Prefill TP×DP` vs. `Decode Attention DP × Wide-EP + MTP`）与四大推理栈（`Mooncake / Dynamo / vLLM V1 / SGLang`）选型及容量测算指南（`#741`）

> **Language / 语言**: **简体中文** | [English](./enterprise-pd-disaggregation-layerwise-kv-overlap-asymmetric-parallelism-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/pd-disaggregation-layerwise-kv-asymmetric-parallelism-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-pd-disaggregation-layerwise-kv-overlap-asymmetric-parallelism-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-pd-disaggregation-layerwise-kv-overlap-asymmetric-parallelism-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_pd_disaggregation_layerwise_kv_overlap_asymmetric_parallelism_sizer/run.py)

![PD Disaggregation Layer-Wise KV Overlap & Asymmetric Parallelism Summary](../../assets/svg/enterprise-pd-disaggregation-layerwise-kv-overlap-asymmetric-parallelism-sizer-faq-summary.svg)

---

## 📌 一、3 分钟核心结论卡片（Executive Summary for Cloud & AI Solution Architects）

当企业 AI 平台同时承载 **长上下文知识库 RAG 与多步 Tool-Use Agent（峰值 `240 QPS`，平均输入 $L_{\text{in}} = 24,576$ Tokens，共享前缀命中率 `65%` 即每请求增量计算 `8,602` Tokens，平均输出 $L_{\text{out}} = 640$ Tokens，业务 SLA：$\text{P99 TTFT} \le 450\text{ ms}$ 且 $\text{P99 TPOT} \le 16.0\text{ ms}$）** 时，架构师面临的核心矛盾是：**Prefill 阶段是算力受限（Compute-Bound，算术强度 $>280\text{ FLOPs/Byte}$），而 Decode 阶段是显存带宽受限（Memory-Bandwidth-Bound，算术强度 $<18\text{ FLOPs/Byte}$）**。

1. **为什么“混部连续批处理 + 分块预填充（Colocated Continuous Batching + Chunked Prefill）”在长上下文高并发下必然违约？**
   - 即使将 `8,602` 个未命中 Token 切分为 `2,048` 大小的 Chunk 与 Decode 拼成混合 Batch（Piggyback），每个 Chunk 仍需约 `48 ms` 的密集矩阵乘计算，导致同卡正在流式输出的 Decode 请求每隔几步就出现一次 **`64.5 ms` 的步间卡顿尖峰（`P99 ITL` 超标 `4.03×`）**。
   - 更致命的是，混部强迫 Prefill 与 Decode 采用**完全相同的并行切分度数**（例如为了放得下权重而被迫全员跑 `TP=8`），既浪费了 Prefill 的算力并行效率，又让 Decode 陷入高频 `All-Reduce` 或专家负载倾斜泥潭，需要 **`88× H200`** 仍仅有 **`51.2%` 的双指标达标率（`SLA Goodput`）**。
2. **破局黄金架构：非对称 `PD 分离`（`Prefill TP=2/4 × DP` + `Decode Attention DP × Wide-EP + 原生 MTP`）+ `NIXL / Mooncake` 逐层 `KV Cache` 流式重叠传输（`88%` 隐藏率）+ `Dynamo` `1.8s` 弹性 `Flex` 节点翻转！**
   - **逐层异步 RDMA 流水线（Layer-Wise KV Streaming Overlap）**：不等全部 `61/80` 层算完再拷贝 KV，而是在第 $l$ 层 Prefill 完成瞬间，由 `NIXL / Mooncake Transfer Engine` 通过 `400G GPUDirect RDMA` 异步推送第 $l$ 层 KV，与第 $l+1$ 层矩阵计算实现 **`88.0%` 时间重叠**，将单次请求暴露在外的跨机 KV 传输耗时从 `5.85 ms` 压缩至 **`0.70 ms`**！
   - **配合 `DeepSeek MLA FP8`（`34.31 KiB/tok` vs. `GQA-8 FP8` `160 KiB/tok`）**：将 `240 QPS` 下的跨机增量 KV 聚合带宽从 `GQA-8 BF16` 的 `630.0 GB/s`（`GQA-8 FP8` 的 `315.0 GB/s`）压降至 **`67.5 GB/s`（削减 `-78.6%`）**，双轨 `400G RDMA` 即可轻松承载。
   - **端到端收益**：将集群总规模从 `88× H200` 压降至 **`32× H200`（`12P + 4 Flex + 16D`，省卡 `-63.6%`）**，`P99 TTFT` 提速 **`6.24×`（`2,120 → 340 ms`）**，`P99 TPOT` 提速 **`4.48×`（`64.5 → 14.4 ms`）**，`SLA Goodput` 跃升至 **`99.5%`**，3 年总 TCO 从 `$5,741,472` 压至 **`$2,087,808`（净省 `$3,653,664 / -63.6%`，单百万达标 Token 成本仅 `$0.048`）**！

```mermaid
flowchart LR
    Req["240 QPS 企业流量\n(L_in=24K · 65% 前缀命中 · L_out=640)"] --> Router["KV-Aware 智能网关\n(Envoy GIE EPP / Mooncake Conductor)"]
    Router -->|"增量 8,602 Tok (算力密集)"| PPool["Prefill 池: 12× H200 (+4 Flex)\n(紧凑 TP=2/4 × DP · 算力 MFU 68.5%)"]
    PPool -->|"逐层 GPUDirect RDMA 流式推送\n(MLA 0.281 GiB/req · 88% 重叠 · 仅暴露 0.70ms)"| DPool["Decode 池: 16× H200\n(Attn DP × Wide-EP DeepEP + 原生 MTP 1.82x)"]
    DPool --> Out["P99 TTFT: 340ms (快 6.24x)\nP99 TPOT: 14.4ms (快 4.48x)\n32× H200 省卡 63.6% · 3年省 $365.4万"]
```

---

## 🔍 二、架构师灵魂拷问 Q&A（机理拆解与白板手算公式）

### Q1：为什么 `PD 分离` 不会因为“跨节点传输几个 GB 的 KV Cache”反而把 `TTFT` 拖慢？架构师如何手算跨节点 `KV` 传输带宽与暴露延迟？

许多初次接触 `PD 分离` 的架构师担心：“把整段 `24K` 上下文的 KV Cache 从 Prefill 节点拷到 Decode 节点，网络岂不是成了新瓶颈？”——这里有 **三重减法手算逻辑**：

1. **第一重减法（只传未命中的增量 Token，且优先采用 `FP8 KV` 或 `MLA`）**：
   设输入总长 $L_{\text{in}} = 24,576$，全局分布式 Prefix Cache 命中率 $h = 65\%$，则仅需 Prefill 计算并增量跨机传输 $L_{\text{delta}} = 24,576 \times (1 - 0.65) = \mathbf{8,602\text{ Tokens}}$：
   $$V_{\text{KV\_req}} = L_{\text{delta}} \times \text{Bytes/tok}_{\text{KV}}$$
   - 若为 **`GQA-8 BF16`**（`320 KiB/tok`）：$V_{\text{KV\_req}} = 8,602 \times 320\text{ KiB} = \mathbf{2.625\text{ GiB/req}}$，`240 QPS` 聚合流量高达 **`630.0 GB/s`**（需 `14` 张 `400G NIC` 满载）。
   - 若为 **`GQA-8 FP8`**（`160 KiB/tok`）：$V_{\text{KV\_req}} = \mathbf{1.313\text{ GiB/req}}$，`240 QPS` 聚合流量降至 **`315.0 GB/s`**。
   - 若为 **`DeepSeek MLA FP8`**（`34.3125 KiB/tok`）：$V_{\text{KV\_req}} = 8,602 \times 34.3125\text{ KiB} = \mathbf{0.2815\text{ GiB/req (288.3 MiB)}}$，`240 QPS` 聚合流量骤降至 **`67.5 GB/s`（比 GQA-8 FP8 再省 `-78.6%`）**！
2. **第二重减法（逐层流式重叠 `Layer-Wise Streaming Overlap`，隐藏 `88%` 传输时间）**：
   - **传统串行拷贝（Stop-and-Copy）**：等全部 $L_{\text{layers}}=61$ 层算完后一次性发送 `288.3 MiB`，在单轨 `400G RDMA`（有效吞吐 $BW_{\text{nic}} = 48.2\text{ GB/s}$）上耗时：
     $$T_{\text{serial}} = \frac{0.2815\text{ GiB}}{48.2\text{ GB/s}} \approx \mathbf{5.85\text{ ms}}$$
   - **逐层异步流式传输（`NIXL / Mooncake / SGLang` Layer-Wise Hook）**：第 1 层 Prefill 算完立即触发 DMA 引擎通过 `GPUDirect RDMA` 后台发送第 1 层 KV（仅 `4.73 MiB`），同时 GPU Tensor Core 无停顿计算第 2 层。由于单层 Prefill 计算耗时（`~3.8 ms`）远大于单层 KV RDMA 传输耗时（`~0.096 ms`），前 `60` 层的传输 **100% 被下一层计算掩盖**，最终计入 `TTFT` 的暴露延迟仅剩最后一层 + 控制面握手：
     $$T_{\text{KV\_exposed}} = (1 - \eta_{\text{overlap}}) \cdot T_{\text{serial}} = (1 - 0.88) \times 5.85\text{ ms} = \mathbf{0.70\text{ ms}}$$

---

### Q2：在 Dense（`70B / 405B`）与稀疏 MoE（`DeepSeek-V3/R1 671B`）上，`TP / PP / DP / EP` 与投机解码（`MTP / EAGLE-3`）的最佳切分组合分别是什么？

| 并行与加速维度 | 改善的核心指标 | 通信原语与频次（每生成 1 Token） | 硬件互连底线红线 | Dense `70B / 405B` 黄金切分 | MoE `671B`（激活 `37B`）黄金切分 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **张量并行 (`TP`)** | 降低单请求 `TTFT` 与 `TPOT`（多卡聚合 HBM 带宽） | 每层 `2` 次 `AllReduce`（80 层共 **`160` 次同步屏障/tok**） | **强制锁死在单机 `NVLink` 或 `NVL72 MNNVL` 域内（严禁跨机跑以太网/IB TP！）** | `70B FP8`: **`TP=2/4`** (`H200`)<br>`405B FP8`: **`TP=8`** (单机 `8×H200`) | **Prefill**: `TP=4 × DP`<br>**Decode**: **禁用跨机 TP**，改用 `Attention DP` |
| **流水线并行 (`PP`)** | 跨机装下超大模型权重（点对点极小通信量） | 仅层间边界发送激活张量 `Send/Recv`（几 MB） | 可跑在跨机 `100G–400G RDMA` 甚至跨机房 `DCI` 上 | 仅在 `80GB H100` 跑 `405B` 时用 `TP=8 × PP=2`；`H200` 优先单机 `TP=8` 免气泡 | 在线低延迟推理**不推荐 `PP`**（气泡拉高 `TPOT`）；离线大吞吐批处理可用 |
| **数据并行 (`DP` / `Attention DP`)** | 线性扩展集群总 `QPS / TPS` 吞吐，消除跨卡同步 | 请求级零通信；MoE 下配合专家层 `All-to-All` | 无特殊要求（配合前端 `KV-Aware` 路由保住缓存命中） | 按流量水平扩缩多组独立 `TP=2/4` 副本 | **Decode 核心抓手**：每张卡独立跑 `Attention DP`（各自维护本地 `MLA KV`） |
| **专家并行 (`EP` / `Wide-EP`)** | 将 `671B` 稀疏专家均摊至 `16–72` 卡，释放海量 KV 显存 | 每层 `2` 次 `All-to-All`（`Dispatch + Combine`，58 层 MoE 共 **`116` 次/tok**） | 必须启用 **`DeepEP` 纯 GPU 发起 `IBGDA`** + 双微批乒乓重叠 + `EPLB` 热专家复制 | N/A（稠密模型无路由专家） | **Decode 标配 `Attention DP=16 × EP=16`**（2 台 `H200`）或 **`EP=32/72`** |
| **投机解码 (`MTP / EAGLE-3`)** | 在中小并发下将单流 `TPOT` 提速 **`1.8×–2.4×`** | 每次前向一次并行验证 `k=3~4` 个草稿词（共享同一次权重读取） | 需预留额外 `2%–5%` 显存存放轻量头（如 `DeepSeek MTP 14B`） | **交互池（$B_{\text{local}} \le 32$）开启 `EAGLE-3`**；当 $B_{\text{local}} > 48$ 算力饱和时自动动态关断 | **开启原生 `MTP`（接受率 $\alpha \approx 0.82$，步均产出 `1.82` 词）**，单流 `TPOT` 从 `24.8ms` 压至 **`14.4ms`** |

---

## 📊 三、四大生产推理方案（`Colocated` vs. `vLLM V1` vs. `TensorRT-LLM Dynamo` vs. `SGLang Mooncake`）量化选型矩阵

针对 **`240 QPS`（`L_in = 24,576`，`65%` 前缀命中，`L_out = 640`）** 企业生产负载：

| 评估维度 | 方案 1：传统同池混部基线<br>(`Colocated + Chunked Prefill`) | 方案 2：`vLLM V1` + `LMCache`<br>标准 `PD 分离` (`GQA-8 FP8`) | 方案 3：`TensorRT-LLM` + `NVIDIA Dynamo`<br>弹性 `PD 分离` (`GQA-8 FP8`) | 方案 4（`#741` 推荐）：`SGLang / Dynamo` + `Mooncake`<br>**非对称 `PD` + 逐层 `MLA` 重叠 + `MTP`** |
| :--- | :---: | :---: | :---: | :---: |
| **并行切分架构** | 全池同构 `TP=8` 混部 | `P: TP=4` / `D: TP=4` | `P: TP=4` / `D: TP=4 + Flex` | **`P: TP=2×DP` · `D: Attn-DP×EP=16 + MTP`** |
| **单请求跨机增量 `KV` 体积** | N/A *(同卡抢占带宽)* | `1.313 GiB / req` | `1.313 GiB / req` | **`0.2815 GiB / req` (`-78.6%`)** |
| **跨节点 `KV` 暴露传输延迟** | N/A *(引发 `64.5ms` Decode 抖动)* | `8.40 ms` *(分块流水)* | `3.20 ms` *(NIXL 零拷贝)* | **`0.70 ms` (`88.0%` 逐层计算重叠)** |
| **集群所需 `H200 (141GB)` 总数** | `88× H200` *(11 台)* | `52× H200` (`24P + 28D`) | `44× H200` (`18P + 4Flex + 22D`) | **`32× H200` (`12P + 4Flex + 16D`，省卡 `-63.6%`)** |
| **`P99 TTFT` 首字延迟 (SLA `≤450ms`)** | `2,120.0 ms` ❌ | `425.0 ms` ✅ | `380.0 ms` ✅ | **`340.0 ms` ✅（比混部提速 `6.24×`）** |
| **`P99 TPOT / ITL` (SLA `≤16ms`)** | `64.5 ms` ❌ | `15.8 ms` ✅ | `15.1 ms` ✅ | **`14.4 ms` ✅（比混部提速 `4.48×`）** |
| **双 SLA 达标有效吞吐率 (`Goodput`)** | `51.2%` | `95.4%` | `98.2%` | **`99.5%` (`+48.3 pts`)** |
| **3 年总拥有成本 (`3-Year TCO`)** | `$5,741,472` | `$3,392,688` | `$2,870,736` | **`$2,087,808`（3 年净省 `$3,653,664`）** |
| **单百万达标 Token 成本 (`$/1M Goodput`)** | `$0.258 / 1M` | `$0.082 / 1M` | `$0.068 / 1M` | **`$0.048 / 1M`（成本降低 `5.38×`）** |

---

## 🛠️ 四、四大主流推理与 `PD` 编排开源栈适用边界对比

1. **`Mooncake + SGLang`（长上下文 RAG、多轮 Agent 与大规模稀疏 MoE 首选）**：
   - `SGLang` 原生内置 `RadixAttention` 前缀树、零开销语法受限解码（`XGrammar`）以及针对 `DeepSeek MLA + DeepEP IBGDA + 双微批重叠 + 原生 MTP` 的生产级实现；配合 `Mooncake Transfer Engine` 的多轨 RDMA 拓扑感知零拷贝传输，在长文 RAG 与 MoE 场景下单卡 Goodput 最高。
2. **`NVIDIA Dynamo + NIXL + TensorRT-LLM / vLLM V1`（异构存储卸载与昼夜潮汐弹性配比首选）**：
   - `Dynamo` 提供全局 `KV-Aware Router`、跨四级存储（`HBM ↔ Host DDR5 ↔ Local NVMe ↔ 3FS/GDS`）统一抽象库 `NIXL`，以及根据实时排队深度在 **`1.8 秒` 内将空闲节点在 Prefill 与 Decode 角色间热翻转（Warm Role-Flipping）** 的能力，消除早间长文高峰（`5P:3D`）与晚间代码/CoT 高峰（`2P:6D`）的配比失衡。
3. **`vLLM V1 + LMCache`（百种模型快速上线、多云异构芯片标准化底座首选）**：
   - `vLLM V1` 重构了零开销异步调度器与 `Piecewise CUDA Graph`，支持超 `100+` 模型架构与 `NVIDIA / AMD MI300X / 昇腾 / TPU` 多硬件后端；搭配 `LMCache` 可快速为存量 K8s 集群补齐跨实例 KV 共享与 PD 分离能力。

---

## ✅ 五、生产落地核对清单（Pre-Production Checklist）

- [ ] **严禁在 `≤8 GPU` 或无 RDMA（仅万兆 TCP）的集群强开跨机 `PD 分离`**：当集群规模 `<16 GPU` 或网络带宽 `<100 Gbps RDMA` 时，跨机 KV 拷贝耗时（`>80 ms`）会彻底抵消分离收益，此时应保持**单机混部 + `Chunked Prefill (chunk_size=2048)` + `Piecewise CUDA Graph`**。
- [ ] **开启逐层异步 KV 传输钩子（Layer-Wise Non-Blocking KV Push）**：在 `Mooncake / NIXL / SGLang` 中确认启用逐层流式推送而非整层阻塞等待，确保跨机传输暴露延迟 `<1.5 ms`。
- [ ] **实施非对称并行配置**：Prefill 池采用最小能装下权重的 `TP=2/4`（最大化算力 MFU），Decode 池采用 `Attention DP × Expert EP`（MoE）并锁死 `TP` 在单机 NVLink 域内。
- [ ] **为投机解码（`MTP / EAGLE-3`）配置动态批次关断阈值（`speculative_disable_by_batch_size: 48`）**：在 `B_local <= 32` 时吃满 `1.8×–2.2×` 单流加速，在突发高并发 `B_local > 48` 时自动旁路草稿头以保护集群峰值总吞吐。
