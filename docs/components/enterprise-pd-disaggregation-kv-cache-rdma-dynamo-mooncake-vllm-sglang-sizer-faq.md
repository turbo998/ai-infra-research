# 企业级 PD 分离（Prefill-Decode Disaggregation）vs. 混部 Chunked Prefill 黄金分水岭、跨节点 KV Cache RDMA 带宽手算与四大推理栈（NVIDIA Dynamo / Mooncake / vLLM V1 / SGLang）选型精算指南（#837）

> **核心结论（3 分钟速读版）**：在承载 **`600 QPS` 长输入企业 RAG 与多轮 Agent（平均输入 `16,384` Tokens、输出 `512` Tokens）** 时，如果沿用传统的 **共池混部（Colocated Continuous Batching + Chunked Prefill）**，计算受限（Compute-Bound）的长 Prompt Prefill 块会周期性霸占 GPU SM 与 L2/HBM 通道，把同卡正在流式输出的 Decode 步间延迟（`P99 ITL`）从理想的 `12ms` 硬生生拽高到 **`64.5 ms`（严重突破 `<14.5ms` 交互红线）**，导致有效 SLA 达标吞吐（`Goodput`）暴跌至 **`31.4%`**，迫使企业通过压低单机并发硬堆 **`88× H200`（3 年 TCO `$6.34M`）**。通过实施 **三层弹性 PD 分离与零拷贝 KV 传输架构**：① **物理隔离 `12P + 4Flex + 16D` 弹性池**（`12× H200` 专跑高算力密度 Prefill，`16× H200` 专跑高 HBM 带宽利用率 Decode，外加 `4× H200` 零重启双模 Flex 节点在日间 RAG 与夜间 CoT 间 `50ms` 秒级翻转配比）；② **全局 Radix 前缀缓存（`84.0%` 命中率）+ `MLA FP8` 增量 KV 传输**（将跨节点 KV 带宽从粗暴全量 `GQA-8` 的 `1,500 GB/s` 暴砍 **`-96.3%` 至 `55.3 GB/s`**）；③ **逐层流水线 `GPUDirect RDMA Write`（`NVIDIA Dynamo NIXL / Mooncake / SGLang`，计算第 $l+1$ 层时异步 RDMA 直传第 $l$ 层 KV，将暴露交接延迟从整块拷贝的 `285ms` 压至 `0.45ms`）**，可将 `P99 ITL` 压至 **`12.4 ms`（提速 `5.20×`）**，`P99 TTFT` 压至 **`265 ms`**，SLA Goodput 拉升 **`3.17×` 至 `99.5%`**，并将集群规模从 `88× H200` 缩减至 **`32× H200`（`-63.6%`，3 年净省 `$4.03M`）**。

![企业级 PD 分离 vs 混部 Chunked Prefill、跨机 KV RDMA 带宽手算与四大推理栈对比图](../../assets/svg/enterprise-pd-disaggregation-kv-cache-rdma-dynamo-mooncake-vllm-sglang-sizer-faq-summary.svg)

---

## 一、核心结论卡片（Architect's Quick-Glance Summary）

| 评估维度 | ⛔ 共池混部 + Chunked Prefill（Colocated Baseline） | ⚠️ 朴素全量 Stop-and-Copy PD 分离 | ✅ 弹性 `12P+4Flex+16D` + 84% Prefix + 逐层 RDMA（Target） | 架构收益与工程边界 |
| :--- | :--- | :--- | :--- | :--- |
| **Prefill 与 Decode 干扰** | 16K Prefill 周期性打断同卡 Decode 步 | 物理隔离无干扰，但整块拷贝阻塞首字 | **物理隔离 + 逐层流水 `GPUDirect RDMA`（暴露交接仅 `0.45ms`）** | 彻底根除长 Prompt 引发的吐字卡顿 |
| **流式步间尾延迟（P99 ITL）** | `64.5 ms`（肉眼可见一顿一顿卡壳） | `13.2 ms` | **`12.4 ms`（提速 `5.20×`，稳守 `<14.5ms` 红线）** | Decode 池纯跑 `B=128+` 访存微批 |
| **首字尾延迟（P99 TTFT）** | `1,420 ms`（排队等 Chunk 切分） | `540 ms`（含 `285ms` 整块 KV 拷贝） | **`265 ms`（`84%` Prefix 命中 + 逐层异步传输隐藏 `99.84%` 耗时）** | 首字响应比混部快 **`5.36×`** |
| **跨节点 KV RDMA 总带宽** | `0 GB/s`（机内同卡） | `1,500.0 GB/s`（未缓存 GQA-8 打爆网卡） | **`55.3 GB/s`（仅传 `16%` 未命中增量 + `MLA FP8`，降 `-96.3%`）** | 单机 `400G RoCEv2/IB (50 GB/s)` 轻松承载 |
| **SLA 达标率（Goodput）与卡数** | `31.4%` · **`88× H200`（`$6.34M`）** | `88.2%` · `48× H200`（`$3.46M`） | **`99.5% Goodput` · `32× H200`（`12P+4Flex+16D`，`$2.30M`）** | **3 年净省 `$4.03M`（削减 `-63.6%` GPU）** |

---

## 二、灵魂拷问 Q&A（Cloud & AI Solution Architect 选型与手算必答）

### Q1：为什么有了 `Continuous Batching` 和 `Chunked Prefill`，在长上下文 RAG/Agent 场景下还是必须上 PD 分离？两者的黄金分水岭在哪里？
* **物理冲突机理（Compute-Bound vs. Memory-Bandwidth-Bound）**：
  - **Prefill（首字预填充）** 是高度并行的矩阵乘矩阵（GEMM），算术强度通常 `>500 FLOPs/Byte`，只需 `1~2` 个长请求就能把 GPU Tensor Core 算力吃满（**Compute-Bound**），其优化目标是**低延迟直通**；
  - **Decode（逐词生成）** 则是矩阵乘向量（GEMV），算术强度仅 `1~32 FLOPs/Byte`，每步必须从 HBM 搬运完整激活权重与 KV Cache（**Memory-Bandwidth-Bound**），必须凑够大 Batch（如 `B=64~256`）才能摊薄权重读取开销。
  - **Chunked Prefill 的局限**：虽然把 `16K` Prompt 切成 `8` 个 `2,048` Token 的 Chunk 并把在途 Decode 塞进同一个 Step，但每个 `2,048` Chunk 仍需耗费 **`40~65ms`** 的重算力时间——导致被绑架在同一批次里的所有 Decode 请求被迫跟着等待 `64.5ms`，直接击穿实时语音/交互助手的 `P99 ITL <= 14.5ms` SLA！
* **PD 分离 vs. 共池混部的黄金决策分水岭**：
  - **坚定选共池混部 + Chunked Prefill**：① 集群总规模 **`<= 8~16 张 GPU`**（拆成两池会丧失负载均衡统计复用弹性）；② 短输入场景（$S_{\text{in}} < 2,048$ Tokens）；③ 底层**无 RDMA 网络**（仅有 `10G/25G TCP` 传统云主机网络）。
  - **果断上 PD 分离**：① 集群规模 **`>= 16 张 GPU`**；② 长输入（$S_{\text{in}} \ge 4,096$ Tokens）且对 `P99 TTFT` 与 `P99 ITL` 均有严苛 SLA；③ 具备 **`100G–400G RoCEv2 / InfiniBand RDMA`**（支持 `GPUDirect RDMA` 零拷贝传输）。

---

### Q2：跨节点 KV Cache 传输会不会把网络打爆？如何一步步手算 KV 传输带宽与逐层流水掩盖（Layer-wise Pipelining）？
1. **单请求 KV Cache 体积与集群总带宽手算公式**：
   $$\text{BW}_{\text{KV}} = \text{QPS} \times (1 - h_{\text{prefix}}) \times S_{\text{in}} \times \text{KV}_{\text{byte/tok}}$$
   - **反面教材（无前缀复用 + 标准 GQA-8 FP8 `163.84 KB/tok`）**：单条 `16,384` 请求需传输 `2.56 GB` KV；在 `600 QPS` 下总带宽高达 $600 \times 2.56 = \mathbf{1,536\text{ GB/s}}$（相当于 `31` 根满载的 `400Gbps RDMA` 链路同时狂飙！），且整块算完再传（Stop-and-Copy）在单根 `400G RDMA (45 GB/s 有效带宽)` 上要额外阻塞 **`285 ms`**！
   - **正道解法（全局 `84%` Prefix Cache + `MLA FP8 35.14 KB/tok`）**：Decode 节点本地或共享内存池已持有 `84%` 前缀 KV，Prefill 节点只需计算并跨网推送 **`16%` 未命中增量（`2,621` Tokens = `92.1 MB/请求`）**，全集群总 KV 传输带宽骤降至：
     $$\text{BW}_{\text{KV}} = 600 \times (1 - 0.84) \times 16,384 \times 35.14\text{ KB} \approx \mathbf{55.3\text{ GB/s}} \quad (\text{削减 } \mathbf{-96.3\%}!)$$
2. **逐层流水线 `GPUDirect RDMA Write`（Layer-wise Pipelining）**：
   - Prefill 节点不等全部 61 层算完，而是**每算完第 $l$ 层 Attention KV，立刻通过网卡 `IBGDA / NIXL` 发起异步 `RDMA Write` 直写 Decode 节点预分配好的 Paged HBM 页**，同时 GPU SM 继续计算第 $l+1$ 层 FFN/MoE；
   - 前 60 层的网络传输 **100% 隐藏在 Prefill 计算时间内部**，真正暴露在关键路径上的仅有 **最后 1 层 KV 的传输耗时**：
     $$T_{\text{exposed}} = \frac{92.1\text{ MB} / 61\text{ layers}}{3.4\text{ GB/s per stream}} \approx \mathbf{0.45\text{ ms}} \quad (\text{比 } 285\text{ms 整块拷贝快 } \mathbf{633\times}!)$$

---

## 三、四大主流 PD 分离与 KV 路由架构选型矩阵（Mooncake vs. NVIDIA Dynamo vs. SGLang vs. vLLM V1）

| 评估维度 | **NVIDIA Dynamo (`NIXL` + KV Router)** | **Mooncake (`Transfer Engine` + KVCache Pool)** | **SGLang (`RadixAttention` + Mooncake/NIXL PD)** | **vLLM V1 (`LMCache / NIXL Connector`)** |
| :--- | :--- | :--- | :--- | :--- |
| **核心架构定位** | 全栈分布式推理控制面 + 统一异构传输层 `NIXL`（自动协商 NVLink / IBGDA / RoCE / GDR / SSD） | 以 **中心化分布式 KV Cache 内存/RDMA 池** 为核心的解耦调度底座（Kimi 生产同源） | 原生全局 **RadixTree 前缀路由** + 极致 MoE (`DeepEP` + 双微批重叠) + 轻量级 PD 分离 | 通用性最强（支持 100+ 模型与多硬件后端），通过 `KVConnector` 插件对接 `LMCache/Mooncake/NIXL` |
| **跨节点 KV 传输机制** | `NIXL` 非阻塞零拷贝原语，原生支持跨机柜 `NVL72 MNNVL` 与 `RoCEv2/IB` 自动拓扑选路 | 多网卡聚合（Multi-NIC Striping）`RDMA Write`，可将集群内所有主机闲置 DDR5 聚合成全局 KV 池 | 逐层异步 `Mooncake / NIXL` RDMA 推送，结合 `Cache-Aware Load Balancer` 最大化前缀命中 | 模块化 `vLLM V1 Connector API`，适合将 KV 异步卸载至 `LMCache`（Host DRAM / 远端 Redis/SSD） |
| **动态 `xPyD` 弹性调配** | 内置 `Planner` 按实时 TTFT/ITL 水位自动扩缩 P/D 角色 | 支持基于全局 KV 池水位的弹性 Prefill 卸载与早停 | 支持轻量级 P/D 配比配置与异构芯片混搭（如 H100 P + H200 D） | 依托 K8s `KEDA` / `GIE EPP` 网关插件实现实例级扩缩 |
| **SA 首选适用场景** | **NVIDIA 全家桶（H200 / B200 / GB200 NVL72）大规模企业推理工厂** | **超长上下文（32K–1M）、多轮重度共享 KV 且服务器具备大容量闲置 DDR5 内存池** | **DeepSeek-V3/R1 671B MoE、高并发多轮 Agent 与极致低延迟生产集群** | **多模型混部、异构 GPU 共池与标准化 Kubernetes 企业 AI 平台** |

---

## 四、生产落地核对清单（SA Pre-Production Checklist）

- [ ] **预留 `20%–25%` 双模弹性节点（Flex Workers）**：避免日间（长文档 RAG 重 Prefill `3P:2D`）与夜间（代码/推理 Agent 重 Decode `1P:3D`）流量结构切换时出现一边排队、一边空转。
- [ ] **开启异构 GPU 配对（Heterogeneous PD Pairing）**：Prefill 池优先选用 **算力性价比高** 的卡型（如 `H100 FP8 / B200`），Decode 池优先选用 **大显存 + 超高 HBM 带宽** 的卡型（如 `141GB H200 4.8 TB/s` 或 `AMD MI325X 256GB`）。
- [ ] **强制检验 `GPUDirect RDMA` 零拷贝链路**：上线前运行 `perftest (ib_write_bw --use_cuda)` 与 `nvidia-smi topo -m`，确保网卡与 GPU 同属一个 `PIX/NODE` PCIe Switch 且未绕行 CPU Host Memory。

---

## 五、配套交互式学习与精算工具（Interactive Lab & Sizers）

- 📱 **交互式 H5 精读实验室（含共池卡顿 vs 逐层 RDMA 流水线 SVG 时序图 + 动态 `xPyD` 配比与 KV 带宽计算器）**：[PD 分离黄金分水岭、KV RDMA 带宽手算与四大推理栈沙盘（`docs/h5/pd-disaggregation-kv-rdma-dynamo-mooncake-lab.html`）](../h5/pd-disaggregation-kv-rdma-dynamo-mooncake-lab.html)
- 🧮 **独立生产级 HTML 容量精算器**：[PD Disaggregation & KV RDMA Sizer（`docs/reports/enterprise-pd-disaggregation-kv-cache-rdma-dynamo-mooncake-vllm-sglang-sizer.html`）](../reports/enterprise-pd-disaggregation-kv-cache-rdma-dynamo-mooncake-vllm-sglang-sizer.html)
- 📊 **7-Card 4:5 架构测评简报**：[7-Card Visual Deck（`docs/reports/enterprise-pd-disaggregation-kv-cache-rdma-dynamo-mooncake-vllm-sglang-sizer-cards.html`）](../reports/enterprise-pd-disaggregation-kv-cache-rdma-dynamo-mooncake-vllm-sglang-sizer-cards.html)
- 🐍 **可复现 Python 精算模型**：[`experiments/enterprise_pd_disaggregation_kv_cache_rdma_dynamo_mooncake_vllm_sglang_sizer/run.py`](../../experiments/enterprise_pd_disaggregation_kv_cache_rdma_dynamo_mooncake_vllm_sglang_sizer/run.py)
