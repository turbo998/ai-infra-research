# 企业级异构 GPU PD 分离混搭架构（Compute-Dense Prefill `H100 / B200` × Bandwidth-Dense Decode `H200 141GB / MI325X 256GB`）与跨代 NIXL/Mooncake KV 转换容量精算指南（#842）

> **核心结论（3 分钟速读版）**：在建设或扩容 **`700 QPS` 企业级长文本推理中心（平均输入 `16,384` Tokens、输出 `512` Tokens）** 时，最昂贵的硬件采购误区是**“全集群一刀切全部采购昂贵的 `141GB H200`（同构共池需 `80× H200`，3 年 TCO `$5.76M`）”**——因为 **`H100 (80GB)` 与 `H200 (141GB)` 的 FP8 Tensor Core 峰值算力完全相同（均为 `1,979 TFLOPS`）**！在算力受限（Compute-Bound）且算完即走的 Prefill 阶段，使用 `H200` 不仅对 `TTFT` **零提速**，还会让其高达 `141GB` 的昂贵 HBM3e 显存处于 **`71.6%` 闲置浪费** 状态；相反，访存带宽受限（Memory-Bandwidth-Bound）且需承载数千路 `Little's Law` 在途 KV 的 Decode 阶段，才真正急需 `H200 (4.8 TB/s)` 或 `AMD MI325X (256GB, 6.0 TB/s)`。通过构建 **“算力型 GPU 跑 Prefill × 带宽容量型 GPU 跑 Decode”异构 PD 分离架构**：以 **`16× H100 80GB`（利旧存量卡或选高算力密度 `B200`）作为专属 Prefill 池**，配合 **`16× H200 141GB` 作为专属 Decode 池**，并通过 `NVIDIA Dynamo NIXL / Mooncake` 跨并行度（`Prefill TP=4 → Decode TP=8`）零拷贝 Scatter-Gather RDMA 直写（`0.48ms` 暴露交接），可将 `H200` 采购量削减 **`-80.0%`（`80 → 16× H200`）**，总规模从 `80× H200` 压至 **`16× H100 + 16× H200 = 32 张卡`（`P99 TTFT = 240ms`、`P99 ITL = 11.8ms`、`99.6%` Goodput）**，3 年总 TCO 从 `$5.76M` 压降至 **`$2.24M`（净省 `$3.52M / -61.1%`）**！

![企业级异构 GPU PD 分离混搭架构 H100/B200 Prefill x H200/MI325X Decode 精算全景图](../../assets/svg/enterprise-heterogeneous-gpu-pd-disaggregation-h100-b200-prefill-h200-decode-sizer-faq-summary.svg)

---

## 一、核心结论卡片：主流 GPU 芯片 Prefill 算力性价比 vs. Decode 带宽性价比对标表

| 芯片型号 | 显存容量与类型 | HBM/GDDR 带宽 | FP8 稠密算力 | Prefill 性价比 (`TFLOPS / $`) | Decode 性价比 (`TB/s & GB / $`) | 异构 PD 分离最佳角色定位 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA H100 SXM** | `80 GB HBM3` | `3.35 TB/s` | **`1,979 TFLOPS`** | ⭐⭐⭐⭐⭐（算力与 H200 完全相同，折旧成本低 25%+） | ⭐⭐⭐（80GB 装大模型剩余 KV 捉襟见肘） | **🏆 中大模型（70B/671B）主力 Prefill 池（存量利旧首选）** |
| **NVIDIA H200 SXM** | **`141 GB HBM3e`** | **`4.80 TB/s (+43%)`** | `1,979 TFLOPS` | ⭐⭐⭐（多花钱买了 Prefill 用不上的 61GB 显存） | ⭐⭐⭐⭐⭐（单机 1,128GB + 4.8 TB/s 带宽） | **🏆 主力 Decode 池（承载高并发在途 KV 与低 ITL）** |
| **NVIDIA Blackwell B200** | **`192 GB HBM3e`** | **`8.00 TB/s`** | **`4,500 TFLOPS`** (`9,000` NVFP4) | ⭐⭐⭐⭐⭐（单卡算力顶 2.3 张 H100，32K+ 长文神器） | ⭐⭐⭐⭐⭐（8 TB/s 极速带宽） | **超高并发旗舰 Prefill 池（`8× B200` 顶 `18× H100`）或旗舰 Decode** |
| **AMD Instinct MI325X** | **`256 GB HBM3e`** | **`6.00 TB/s`** | `2,614 TFLOPS` | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐（单机 `2.0 TB` 巨无霸显存池） | **超大上下文 / 多副本 Decode 容量池** |
| **NVIDIA L40S PCIe** | `48 GB GDDR6` | `864 GB/s` | `733 TFLOPS` | ⭐⭐⭐⭐（适合 `≤14B` 小模型或 `ViT` 视觉编码） | ⭐（无 NVLink 且带宽仅 H200 的 18%） | **多模态 `Stage-E (ViT)`、Embedding/Reranker 或 `7B/14B` Prefill** |

---

## 二、灵魂拷问 Q&A（Cloud & AI Solution Architect 选型必答）

### Q1：为什么企业手里明明有上一批买的 `H100 80GB` 集群，上 `DeepSeek 671B` 或长文 RAG 时不该把 `H100` 淘汰闲置，而是应该改造成异构 PD 分离的专属 Prefill 池？
* **打破“木桶短板”思维**：
  - 在同构混部模式下，`80GB H100` 因为显存装不下大并发 KV Cache 且 `3.35 TB/s` 带宽跑 Decode 较慢，常被认为“跑不动新一代大模型”；
  - 一旦拆分为 **异构 PD 分离**：Prefill 节点每次只处理当前正在进入的 `1~4` 条活跃长 Prompt，**算完最后一层立刻通过 `400G RDMA` 把 KV 推送给远端 `H200` Decode 池并立即释放本地 KV 显存**！因此 Prefill 池对显存容量的需求极小，唯一瓶颈就是 **FP8 Tensor Core 峰值算力（TFLOPS）**——而 `H100` 的 FP8 算力（`1,979 TFLOPS`）与更贵的 `H200` **分毫不差（100% 算力平权）**！
  - 将存量 `16× H100` 划为专职 Prefill 池，仅新购 **`16× H200` 作为专职 Decode 池**，即可替代原本需要新购 `80× H200` 的同构方案，直接省下 **`64 张 H200` 的新购 CapEx（3 年净省 `$3.52M / -61.1%`）**！

### Q2：当 Prefill 池采用 `H100 (TP=4)`、而 Decode 池采用 `H200 (TP=8)` 时，跨机 KV Cache 的张量切分形状不同，如何实现零拷贝转换？
* **Paged KV 块对齐 + `NIXL / Mooncake` 网卡 Scatter-Gather RDMA 直写**：
  - 在 `GQA-8`（8 个 KV 头）下，Prefill `TP=4` 每张卡持有 `2` 个 KV 头，而 Decode `TP=8` 每张卡持有 `1` 个 KV 头；对于 `DeepSeek MLA`（所有卡共享同 1 个 576 维压缩潜向量 $c_t^{KV}$），跨不同 TP/DP 度更是天然无需重切分头维度！
  - `NIXL / Mooncake` 传输引擎在发起逐层 `GPUDirect RDMA Write` 时，直接按目标 Decode Rank 的 `Page_Block_ID` 偏移地址将对应半区的 KV 页零拷贝投递到位，全程无需 CPU 介入重排，暴露交接延迟仅 **`0.48 ms`**。

---

## 三、配套交互式学习与精算工具（Interactive Lab & Sizers）

- 📱 **第 457 座交互式 H5 精读实验室（含 H100/B200/H200/MI325X 算力vs带宽四象限 SVG 图 + 异构 P/D 混搭 TCO 计算器）**：[异构 GPU PD 分离混搭与存量 H100 利旧精算沙盘（`docs/h5/heterogeneous-gpu-pd-h100-b200-h200-sizer-lab.html`）](../h5/heterogeneous-gpu-pd-h100-b200-h200-sizer-lab.html)
- 🧮 **独立生产级 HTML 容量精算器**：[Heterogeneous GPU PD Sizer（`docs/reports/enterprise-heterogeneous-gpu-pd-disaggregation-h100-b200-prefill-h200-decode-sizer.html`）](../reports/enterprise-heterogeneous-gpu-pd-disaggregation-h100-b200-prefill-h200-decode-sizer.html)
- 📊 **7-Card 4:5 架构测评简报**：[7-Card Visual Deck（`docs/reports/enterprise-heterogeneous-gpu-pd-disaggregation-h100-b200-prefill-h200-decode-sizer-cards.html`）](../reports/enterprise-heterogeneous-gpu-pd-disaggregation-h100-b200-prefill-h200-decode-sizer-cards.html)
- 🐍 **可复现 Python 精算模型**：[`experiments/enterprise_heterogeneous_gpu_pd_disaggregation_h100_b200_prefill_h200_decode_sizer/run.py`](../../experiments/enterprise_heterogeneous_gpu_pd_disaggregation_h100_b200_prefill_h200_decode_sizer/run.py)
