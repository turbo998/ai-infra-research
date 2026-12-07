# 企业级大模型推理并行切分（TP / PP / DP / EP）与加速方案（MTP/EAGLE-3 投机解码、Radix Prefix Cache、FP8/NVFP4 量化）在 Dense（70B/405B）与稀疏 MoE（DeepSeek 671B）上的通信代价与最优组合精算指南（#838）

> **核心结论（3 分钟速读版）**：在规划 **`800 QPS` 企业大模型推理平台（涵盖 `Llama-3.3-70B / 405B Dense` 与 `DeepSeek-V3/R1 671B MoE`）** 时，最惨重的架构翻车是**“把稠密模型的跨机张量并行（Cross-Node `TP=16`）直接套用在 `671B MoE` 上，且不看并发 Batch 大小无脑常开投机解码”**——这会导致每生成 1 个 Token 触发 **`2L = 122` 次跨节点同步 `All-Reduce` 阻塞（仅网络延迟就吃掉 `+18.6ms/tok`，将 `P99 TPOT` 恶化至 `34.2ms`）**，且把 256 个路由专家切得极碎导致 Tensor Core 利用率暴跌，单卡吞吐仅 `1,480 tok/s`，迫使企业采购 **`112× H200`（3 年 TCO `$8.06M`）**。通过实施 **“按模型拓扑解耦并行 + 条件性自适应加速”黄金组合**：① **稠密模型锁死机内 NVLink `TP`**：`70B FP8` 采用单机 `TP=4 × DP=2`，`405B FP8` 采用单机 `8× H200 (1,128GB HBM3e)` `TP=8`（**零跨机 TP！**）；② **稀疏 MoE 采用 `Attention-DP × Expert-EP (DeepEP)` 解耦并行**：Decode 阶段开启 `Attention-DP=32 × EP=32`，消除跨卡 KV Cache 冗余复制，并通过 `DeepEP Pure-IBGDA` + **双微批乒乓计算通信重叠（Two-Batch Ping-Pong Overlap）** 隐藏 `96%` 的 `All-to-All` 通信；③ **条件性开启加速算子**：在并发 `B <= 36` 时开启原生 **`MTP / EAGLE-3` 投机解码**（单步接收 `2.35` 词，将交互 `TPOT` 压至 **`6.4ms` 快 `2.18×`**），当 `B > 36` 触及算力屋顶拐点（$B_{\text{crit}}=36$）时自动旁路切回 `K=0` 标准解码，配合 **`Block-Scaled FP8` + `86%` Prefix Cache**，可将单卡有效吞吐提升 **`3.11×`（`1,480 → 4,610 tok/s/H200`）**，高并发 `P99 TPOT` 稳定在 **`11.8ms`**，集群从 `112× H200` 缩减至 **`36× H200`（`-67.9%`，3 年净省 `$5.47M`）**。

![企业级 TP/PP/DP/EP 并行切分与 MTP/FP8/Prefix 加速方案在 Dense 与 MoE 上的最优组合全景图](../../assets/svg/enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-sizer-faq-summary.svg)

---

## 一、核心结论卡片：四大并行维度与三大加速技术全景矩阵（Architect's Quick-Glance Matrix）

| 并行/加速技术 | 底层通信原语（每层/每步） | 核心改善指标 | 通信代价与副作用红线 | Dense (70B/405B) vs. MoE (671B) 黄金法则 |
| :--- | :--- | :--- | :--- | :--- |
| **TP（张量并行 Tensor Parallelism）** | 每层 `2× All-Reduce`（Attention + FFN） | **降低单请求 `TTFT` 与 `TPOT`**（多卡并读权重聚合带宽） | 极度依赖微秒级延迟；跨机 RoCE/IB 上跑 TP 会造成灾难性同步停顿 | **铁律：严格锁死在机内 NVLink (`TP≤8`) 或 NVL72 (`TP≤16`) 域内，严禁跨普通机器做 TP！** |
| **PP（流水线并行 Pipeline Parallelism）** | 仅阶段边界 `1× P2P Send/Recv` | **突破单机显存上限**，跨机通信量比 TP 小 `100×` | 存在流水线气泡（Bubble），**不改善单请求 `TPOT`**，仅在微批跑满时保高吞吐 | 仅在没有 H200/MI325X、被迫用双机 80G H100 跑 `405B/671B` 且无低延迟 RDMA 时兜底（`TP=8 × PP=2`） |
| **DP / Attention-DP（注意力数据并行）** | 推理期各副本注意力层**零跨卡通信** | **线性扩展集群 `QPS` 吞吐**，彻底消除 MLA 潜向量跨卡重复存储 | 在 MoE 层前需衔接 `All-to-All` 将不同 DP 副本的 Token 分发给对应专家 | **DeepSeek 671B Decode 标配 `Attention-DP`**：每张卡独立持有不同请求的 MLA KV Cache |
| **EP（专家并行 Expert Parallelism）** | 每层 `2× All-to-All`（Dispatch 分发 + Combine 聚合） | **保持大矩阵 GEMM 效率**，避免把稀疏专家切碎 | 热门专家负载倾斜（Straggler）与跨机 `All-to-All` 小包延迟 | 采用 **`DeepEP (IBGDA)` + 双微批乒乓重叠 + `EPLB` 动态热门专家副本均衡** |
| **投机解码（`MTP / EAGLE-3`）** | 无额外跨机原语（Draft 共享主干特征） | **中低并发（`B ≤ 36`）下将 `TPOT` 提速 `1.8×–2.4×`（`6.4ms`）** | 验证阶段每请求算力乘以 $(K+1)$；当 **`B > 36` 触及算力屋顶时反而降低总吞吐** | **必须配置动态批次阈值门控：当 `running_batch > 36` 时自动将投机步数设为 `K=0`** |
| **量化（`Block FP8 / NVFP4 / W4A16 AWQ`）** | 通信与 KV 传输字节直接减半 | **权重/KV 显存减半，Tensor Core 算力与有效带宽翻倍** | `W4A16 AWQ` 在大 Batch 下存在实时反量化算子开销；粗粒度 INT4 伤推理精度 | **高并发生产首选原生 `Block-Scaled FP8`（Hopper）或 `NVFP4`（Blackwell）；单机显存受限选 `W4A16`** |

---

## 二、灵魂拷问 Q&A（Cloud & AI Solution Architect 选型与手算必答）

### Q1：为什么稠密模型（Llama-70B / 405B）首选机内 `TP`，而稀疏 MoE（DeepSeek-V3/R1 671B）在 Decode 阶段必须切换到 `Attention-DP × Expert-EP`？
1. **跨机 `TP=16` 在 61 层 671B MoE 上的通信死刑手算**：
   - 若将 `671B MoE` 按纯 `TP=16` 跨两台 8 卡机器切分，每生成 1 个 Token 必须执行 $2 \times 61 = \mathbf{122\text{ 次}}$ 跨节点 `All-Reduce` 同步规约；即使单次跨机 RDMA `All-Reduce` 仅耗时 `150 μs`，122 次串行累加也将凭空增加 **`+18.3 ms/token` 的纯通信等待**！
   - 更致命的是，`DeepSeek-V3/R1` 采用 **MLA（Multi-head Latent Attention，仅 1 个共享压缩潜向量头 $c_t^{KV}$）**：如果对 Attention 做 `TP=16`，16 张 GPU 被迫在显存里**重复保存完全相同的 MLA KV Cache 副本（显存浪费 `16×`！）**；同时 256 个路由专家每个专家中间层维度仅 `2048`，再被 `TP=16` 切成 `128` 维的极窄碎片，GPU Tensor Core 的矩阵块填充率跌破 `18%`！
2. **`Attention-DP × Expert-EP` + `DeepEP` 双微批乒乓重叠（Two-Batch Ping-Pong Overlap）**：
   - **Attention 层跑 `DP=32`**：32 张卡各自处理独立的请求批次，**零 KV 重复存储、零 Attention 通信**；
   - **MoE 层跑 `EP=32`**：每张卡完整托管 $256 / 32 = 8$ 个完整个头的路由专家 + 1 个共享专家，矩阵乘算力利用率拉满；
   - **双微批乒乓掩盖**：将当前批次拆为 `Micro-batch A` 与 `Micro-batch B`——当 GPU Tensor Core 正在计算 `Batch A` 的 Attention/MLP 时，网卡通过 `IBGDA (GPU 直发 RDMA)` 异步执行 `Batch B` 的 `All-to-All Dispatch/Combine`（配合 `0-SM Hook` 不抢占计算 SM），**将 `96%` 的跨机通信彻底隐藏在计算背后**！

---

### Q2：投机解码（`DeepSeek 原生 MTP` vs. `EAGLE-3`）为什么在低并发下是“提速神器”，在高并发下却会变成“吞吐杀手”？拐点 $B_{\text{crit}} = 36$ 怎么算？
* **投机解码的算术强度迁移机理**：
  - 在单步自回归 Decode 中，GPU 从 HBM 读取一次 `37B` 激活权重（`37 GB` FP8），若当前并发 `B = 8`，算术强度仅为 $2 \times 37\text{B} \times 8 / 37\text{GB} = \mathbf{16\text{ FLOPs/Byte}}$，远低于 H200 的算力屋顶拐点（`~206 FLOPs/Byte`）——此时 **85%+ 的 Tensor Core 算力处于闲置空转状态**！
  - 开启 **原生 MTP 或 EAGLE-3（单步草拟 $K=3$ 个候选词，连同原词共 $K+1=4$ 个词一起送入主模型做单次并行验证）**：HBM 依然只读 1 次权重，但有效计算 Batch 变为 $4 \times B$，平均每步接受 $\mathbb{E}[\tau] \approx 2.35$ 个 Token，直接将用户感知的 `TPOT` 从 `13.8ms` 压缩至 **`6.4ms`（无损提速 `2.18×`）**！
  - **黄金关断拐点 $B_{\text{crit}} = 36$**：当线上并发请求升高至 $B > 36$ 时，验证批次的总 Token 数达到 $36 \times 4 = 144$，此时算术强度突破屋顶拐点进入 **Compute-Bound（算力受限区）**——任何被拒绝的草稿 Token 都在白白抢占宝贵的 Tensor Core 算力，导致单步耗时翻倍！因此生产引擎必须启用 **自适应批次门控（Adaptive Speculative Gating）**：`B <= 36` 全开 MTP/EAGLE-3 保极致低延迟，`B > 36` 自动降级 `K=0` 保峰值总吞吐。

---

## 三、Dense (70B/405B) 与稀疏 MoE (671B) 生产最佳并行与加速配方表

| 模型规格 | 权重显存 (`FP8`) | 单实例推荐硬件 | Prefill 最佳并行切分 | Decode 最佳并行切分 | 推荐加速算子组合 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Llama-3.3-70B / Qwen-72B (Dense)** | `~72 GB` | 单机 `4× H200`（或 `8× H200` 跑 2 个副本） | **`TP=4 × DP=2`**（机内 NVLink 900 GB/s） | **`TP=4 × DP=2`**（零跨机通信） | `Block-Scaled FP8` + `EAGLE-3 (B≤36)` + `Radix Prefix Cache` |
| **Llama-3.1-405B (Dense)** | `~405 GB` | 单机 `8× H200`（`1,128 GB` 总显存） | **`TP=8`**（单机 8 卡装下，免除双机 H100 `PP=2` 气泡！） | **`TP=8`**（机内 NVSwitch 全互联） | `FP8 KV Cache` + `EAGLE-3 (B≤24)` + `Chunked/PD Split` |
| **DeepSeek-V3 / R1 671B (Sparse MoE)** | `~671 GB` (+`14GB` MTP) | 多机 `32× H200`（或机柜 `GB200 NVL72`） | **`TP=4 × Attention-DP=4 × EP=16`** | **`Attention-DP=32 × EP=32` (`DeepEP` 双微批重叠)** | **原生 `MTP (B≤36)` + `MLA FP8` + `EPLB` 专家负载均衡** |

---

## 四、配套交互式学习与精算工具（Interactive Lab & Sizers）

- 📱 **交互式 H5 精读实验室（含 TP vs DeepEP 双微批乒乓重叠 SVG 图 + 投机解码 $B_{\text{crit}}=36$ 拐点曲线 + 实时并行切分计算器）**：[TP/PP/DP/EP 并行切分与 MTP/FP8/Prefix 加速交互沙盘（`docs/h5/parallelism-tp-pp-dp-ep-speculative-fp8-sizer-lab.html`）](../h5/parallelism-tp-pp-dp-ep-speculative-fp8-sizer-lab.html)
- 🧮 **独立生产级 HTML 容量精算器**：[Parallelism & Acceleration Sizer（`docs/reports/enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-sizer.html`）](../reports/enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-sizer.html)
- 📊 **7-Card 4:5 架构测评简报**：[7-Card Visual Deck（`docs/reports/enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-sizer-cards.html`）](../reports/enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-sizer-cards.html)
- 🐍 **可复现 Python 精算模型**：[`experiments/enterprise_parallelism_tp_pp_dp_ep_speculative_fp8_dense_moe_sizer/run.py`](../../experiments/enterprise_parallelism_tp_pp_dp_ep_speculative_fp8_dense_moe_sizer/run.py)
