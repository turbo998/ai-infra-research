# 企业级异构 GPU 推理舰队分工（`B200 180GB / H200 141GB / H100 80GB / L40S 48GB / AMD MI325X 256GB`）、跨代 PD 混搭（`H100 Prefill → H200 Decode`）与 `NIXL` 跨 TP 转换精算指南（`#921`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-heterogeneous-gpu-pd-h100-b200-h200-mi325x-nixl-921-faq.en.md`)](enterprise-heterogeneous-gpu-pd-h100-b200-h200-mi325x-nixl-921-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#536`)**: **[打开异构 GPU 舰队分工、H100+H200 跨代 PD 混搭与 MI325X 单机 671B 算卡沙盘 H5](../h5/heterogeneous-gpu-pd-h100-h200-mi325x-921-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-heterogeneous-gpu-pd-h100-b200-h200-mi325x-nixl-921-sizer.html](../reports/enterprise-heterogeneous-gpu-pd-h100-b200-h200-mi325x-nixl-921-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-heterogeneous-gpu-pd-h100-b200-h200-mi325x-nixl-921-cards.html](../reports/enterprise-heterogeneous-gpu-pd-h100-b200-h200-mi325x-nixl-921-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [PD 分离与 KV 带宽 (`#911`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-faq.md) · [三道水位线算卡 (`#914`)](enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq.md)

![Enterprise Heterogeneous GPU Fleet & Cross-Generation PD Sizer Summary](../../assets/svg/enterprise-heterogeneous-gpu-pd-h100-b200-h200-mi325x-nixl-921-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟读懂异构混搭降本铁律）

几乎所有大中型企业的机房里都不是单一型号的显卡，而是同时存有 **前两年采购的 `H100 (80GB)`、`L40S (48GB)`，以及今年新采购的 `H200 (141GB)`、`B200 (180GB)` 或 `AMD MI325X (256GB)`**。如果按照传统“同构共池”思路，把老款 `H100` 闲置淘汰、全部新买 `80` 张 `H200` 去跑业务（`$5.76M`），是极大的资本浪费！

1. **物理洞察：`H100 (80GB)` 与 `H200 (141GB)` 的 FP8 算力 `100%` 完全相同（都是 `1,979 TFLOPS`）！**
   - `H200` 贵就贵在 `141 GB HBM3e` 大显存和 `4.8 TB/s` 高带宽（比 H100 的 `3.35 TB/s` 高 `43%`）；
   - 但 **Prefill 阶段是纯计算密集型（Compute-Bound）**，算完立刻把 KV Cache 传走、不在本地囤积大并发 KV！这意味着**用 `H100` 跑 Prefill，速度跟昂贵的 `H200` 一模一样，0 毫秒性能损失**！
2. **跨代异构 PD 混搭黄金配方（`700 QPS @ 16K in / 512 out`）**：
   - 将机房存量已折旧的 **`16× H100 (80GB)` 设为专职 Prefill 池（`TP=4`）**，仅新采购 **`16× H200 (141GB)` 作为专职 Decode 池（`TP=4/8`）**，通过 **`NVIDIA Dynamo NIXL` 自动完成跨代/跨 TP 的 KV 块散列直写**；
   - **新购 H200 卡数从同构混部的 `80` 张骤降至 `16` 张（削减 `-80.0%` 新采购 CapEx）**，同时保持 `P99 TTFT = 240 ms`、`P99 ITL = 11.8 ms`，3 年总 TCO 从 `$5.76M` 压至 **`$2.24M`（净省 `$3.52M / -61.1%`）**！
3. **单机满血部署 `DeepSeek-R1 671B MoE` 的显存怪兽对比（`8× H200` vs. `8× AMD MI325X`）**：
   - 单台 `8× H200` 总显存 `1,128 GB`（按 `88%` 安全水位并扣运行时后可用 `959 GB`），装完 `671 GB` FP8 权重后，只剩 **`288 GB` 可用 KV Cache**；
   - 单台 **`8× AMD MI325X (256GB/卡)`** 总显存高达 **`2,048 GB`**（可用 `1,726 GB`），装完 `671 GB` 权重后仍留有惊人的 **`1,055 GB` 空闲 KV 空间（是单机 H200 的 `3.66 倍`！）**，无需跨机 RDMA 即可单机扛下高并发长上下文 `671B`！

---

## ⚖️ 二、主流五款企业级 GPU 硬件特长与最佳角色分工矩阵（Role Matrix）

| GPU 硬件型号 | 显存容量 | 显存带宽 | FP8 / FP4 算力 | 硬件特长画像 | 架构师最佳生产分工定位 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA L40S** | `48 GB` GDDR6 | `0.86 TB/s` | `733 TFLOPS` | 性价比高、风冷机柜即插即用 | **专职跑 `8B` 伴飞安全护栏（`#909`）、双门禁语义缓存/Reranker（`#917`）、`RapidOCR` 与 `FIM` 快轨** |
| **NVIDIA H100 SXM** | `80 GB` HBM3 | `3.35 TB/s` | **`1,979 TFLOPS`** | **算力与 H200 完全相同**，仅显存偏小 | **PD 分离中的专职 `Prefill` 算力池（`100%` 满血发挥 `1,979 TFLOPS`，利旧首选！）** |
| **NVIDIA H200 SXM** | `141 GB` HBM3e | **`4.80 TB/s`** | `1,979 TFLOPS` | HBM3e 容量与带宽双优 | **PD 分离中的专职 `Decode` 带宽池，或 `70B/405B` 主力推理池** |
| **AMD Instinct MI325X** | **`256 GB` HBM3e** | **`6.00 TB/s`** | `2,614 TFLOPS` | **单机 8 卡 `2,048 GB` 巨无霸显存** | **单机免跨机部署满血 `671B MoE`（留出 `1,055 GB` KV）与超长上下文 Decode 池** |
| **NVIDIA B200 / GB200** | `180–192 GB` | **`8.00 TB/s`** | **`4,500` FP8 / `9,000` FP4** | 原生 `NVFP4` + `1.8 TB/s` NVLink 5 | **超高并发 `671B/1T+ MoE` 旗舰底座（需配套 `>45kW` 冷板液冷机柜）** |

---

## 🏗️ 三、异构跨代 PD 分离（`H100 Prefill → NIXL → H200 Decode`）架构图

```mermaid
flowchart LR
    Req["企业长文本请求 (700 QPS @ 16K/512)"] --> Router["NVIDIA Dynamo KV-Aware Router"]

    subgraph LegacyPool["存量利旧专职 Prefill 池: 16× H100 (80GB · TP=4)"]
        H100["H100 SXM 实例 (FP8 算力 = 1,979 TFLOPS = 100% H200!)<br/>算完每层 Prefill 立即释放，无需大容量显存囤积 KV<br/>P99 TTFT = 240 ms (0 性能妥协!)"]
    end

    subgraph NIXL["NIXL 跨代/跨 TP 零拷贝传输层 (400G RoCEv2)"]
        Xfer["自动完成 H100 (TP=4) ➔ H200 (TP=4/8) 的 KV 头散列重排<br/>GPUDirect RDMA Write 直写目标显存分页"]
    end

    subgraph NewPool["新购精锐专职 Decode 池: 16× H200 (141GB · 4.8 TB/s)"]
        H200["H200 SXM 实例 (141GB 大显存全部用来装在途并发 KV!)<br/>纯享 4.8 TB/s HBM3e 带宽 · P99 ITL = 11.8 ms<br/>新购 H200 数量从 80 张暴降 -80% 至 16 张 (3年净省 $3.52M!)"]
    end

    Router --> H100 --> Xfer --> H200
```

---

## ✅ 四、生产落地核对清单（SA Pre-Production Checklist）

- [ ] **严禁把存量 `H100` 降级闲置**：在 PD 分离架构中将 `H100` 100% 编入专职 `Prefill` 池，新购 `H200 / MI325X` 100% 编入专职 `Decode` 池；
- [ ] **严禁拿 `141GB H200` 跑 `0.5B–8B` 的 Embedding、Reranker、OCR 或安全护栏小模型**：一律卸载至高性价比 **`L40S`**；
- [ ] **中低并发（`< 150 QPS`）私有化部署 `671B MoE` 且无多机 RDMA 时，优先选单台 `8× MI325X (2TB HBM)`**，单机即可留出 `1,055 GB` 充裕 KV 空间。
