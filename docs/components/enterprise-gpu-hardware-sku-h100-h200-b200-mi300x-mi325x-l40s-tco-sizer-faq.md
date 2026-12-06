# 企业级异构智算芯片（`GPU SKU`）横向选型与单 Token 成本算卡指南：`NVIDIA L40S` vs. `H100` vs. `H200` vs. `Blackwell B200` vs. `AMD MI300X / MI325X`（#811）

> **Language / 语言**: **简体中文** | [English](./enterprise-gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-sizer-faq.en.md) · [📱 打开交互式 H5 精读与异构 GPU 选型沙盘](../h5/gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-lab.html) · [🧮 打开独立交互计算器 (Sizer)](../reports/enterprise-gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-sizer.html) · [🃏 查看 7-Card 4:5 评测报告](../reports/enterprise-gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_gpu_hardware_sku_h100_h200_b200_mi300x_mi325x_l40s_tco_sizer/README.md) · [返回总目录](../full-catalog-zh.md)

![企业级异构 GPU SKU 选型 L40S vs H100 vs H200 vs Blackwell B200 vs AMD MI300X/MI325X 算卡总览](../../assets/svg/enterprise-gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速览）

| 评估维度 | `NVIDIA L40S` (`48GB GDDR6` · PCIe 无 NVLink) | `NVIDIA H100 SXM` (`80GB HBM3` · `3.35 TB/s`) | `NVIDIA H200 SXM` (`141GB HBM3e` · `4.8 TB/s`) ✅ | `AMD Instinct MI300X / MI325X` (`192GB / 256GB HBM3e` · `5.3–6.0 TB/s`) ✅ | `NVIDIA Blackwell B200` (`192GB HBM3e` · `8.0 TB/s` · `NVFP4`) 🚀 |
|---|---|---|---|---|---|
| **单卡与整机 (8卡) 显存容量** | `48 GB` / `384 GB` | `80 GB` / `640 GB`（**单机装不下 `671B FP8`！**） | **`141 GB` / `1,128 GB`**（单机轻松装下 `671B FP8` + `457GB` KV） | **`192–256 GB` / `1,536–2,048 GB`**（单机最大显存之王！） | **`192 GB` / `1,536 GB`**（配合 `NVFP4` 等效 `3,072 GB`！） |
| **单卡显存带宽与机内互连** | `864 GB/s` / PCIe `64 GB/s`（跨卡 `TP` 极慢） | `3,350 GB/s` / NVLink `900 GB/s` | **`4,800 GB/s` (`+43.3%`)** / NVLink `900 GB/s` | **`5,300–6,000 GB/s`** / Infinity Fabric `896 GB/s` | **`8,000 GB/s` (`+66.7%`)** / NVLink 5 `1,800 GB/s` |
| **稠密 `FP8` / `FP4` 峰值算力** | `733 TFLOPS` (FP8 Sparse) | `1,979 TFLOPS` (FP8) | `1,979 TFLOPS` (FP8) | `2,614 TFLOPS` (FP8) | **`4,500 TFLOPS` (FP8) / `9,000 TFLOPS` (NVFP4)** |
| **跑 `671B MoE @ 1,000 QPS` 单卡有效 Goodput** | 不适用（跨卡 PCIe 崩溃） | `1,120 tok/s/GPU`（被迫跨 2 台节点切分，通信折损大） | **`2,050 tok/s/GPU`（比 H100 高 `1.83×`！）** | **`2,280 tok/s/GPU`（大显存高 Batch 优势显著）** | **`6,850 tok/s/GPU`（比 H200 高 `3.34×`，比 H100 高 `6.12×`！）** |
| **承载 `1,000 QPS` (`8K/512`) 所需卡数** | 不适用大模型主力池 | **`144× H100`（18 台节点）** | **`80× H200`（10 台节点 · 比 H100 少买 `64` 张卡！）** | **`64× MI325X`（8 台节点 · 单机超大 KV 池）** | **`24× B200`（3 台节点 · 极致密度）** |
| **3 年全包单价与集群总 TCO** | `$1.15/hr`（适合小模型/网关） | `$2.62/hr` · **`$991.5万`** | `$2.98/hr` (`+13.7%` 单价) · **`$630.0万`（省 `-36.5%`！）** | `$2.74/hr` · **`$460.8万`（省 `-53.5%`！）** | `$4.34/hr` · **`$273.6万`（省 `-72.4%`！）** |
| **折算每百万达标 Token 成本 (`$/1M`)** | `$0.045/1M`（仅限 `<14B`） | `$0.068 / 1M` ❌ | **`$0.043 / 1M` ✅** | **`$0.032 / 1M` ✅（单机大显存性价比冠军）** | **`$0.019 / 1M` 🚀（全周期最低 Token 成本总冠军）** |

---

## 2. 灵魂拷问 Q&A：为什么 H200 单卡租金比 H100 贵 14%，跑大模型的 3 年总成本却反而比 H100 便宜 36.5%？（Real-World Pain Points）

### Q1：在采购 `H100 (80GB)` 与 `H200 (141GB)` 时，为什么只比“单卡小时租金”会做出完全错误的决策？
1. **第一道分水岭：单台 8 卡节点能否装下满血 `671B FP8`（`640 GB` vs `1,128 GB`）**：
   - `DeepSeek-R1/V3 671B` 在 `FP8` 下仅模型静态权重就要占用 **`671 GB`** 显存！
   - 一台 `8× H100 (80GB)` 节点的总显存只有 **`640 GB`——连模型权重都装不下（直接 OOM）**！因此用 H100 部署 `671B` 必须至少把 1 个实例跨 2 台机器（`16× H100`），立刻引入跨机 RDMA 通信损耗，且留给 KV Cache 的空间极其局促；
   - 而一台 `8× H200 (141GB)` 节点拥有 **`1,128 GB` HBM3e 显存**，装完 `671 GB` 权重后还剩 **`457 GB` 显存** 可以容纳海量并发 KV Cache！加上 H200 的 **`4.8 TB/s` 显存带宽（比 H100 的 `3.35 TB/s` 快 `+43.3%`）**，单张 H200 的实际有效 Goodput 达到 H100 的 **`1.83×`**——用 **`+13.7%` 的单卡溢价换来 `1.83×` 的吞吐**，使 `1,000 QPS` 总成本从 `$991.5万` 直降至 **`$630.0万`（净省 `$361.5万 / -36.5%`）**！

### Q2：`AMD Instinct MI300X / MI325X (192GB–256GB)` 与 `NVIDIA L40S (48GB)` 在企业智算平台中的最佳定位边界在哪里？
1. **`AMD MI300X (192GB) / MI325X (256GB)` —— “单机巨型显存与高并发 Decode 性价比杀手”**：
   - 单台 8 卡 `MI300X` 拥有 **`1,536 GB` HBM3**，`MI325X` 更达 **`2,048 GB`（2 TB！）HBM3e** 与 `6.0 TB/s` 带宽！
   - 在 `vLLM / SGLang` 全面集成 AMD **`AITER`（AI Tensor Engine for ROCm）** 高性能算子库后，`MI300X/MI325X` 在单机闭环推理（如单机跑 `Llama-3.1-405B BF16/FP8` 或 `DeepSeek-671B FP8` 超大 Batch Decode）上完全不需要跨机切分，且云上/硬件采购单价比同代 NVIDIA 低 `15%–25%`，在 `1,000 QPS` 下仅需 **`64× MI325X`（`$460.8万`，比 H100 省 `-53.5%`）**！
   - **选型边界**：单机或小规模（`≤32` 卡）大显存推理首选 `MI300X/MI325X`；涉及超大规模跨机 `EP=64`（依赖 `DeepEP / NVL72`）或重度自定义 CUDA 算子时首选 **`H200 / Blackwell B200`**。
2. **`NVIDIA L40S (48GB GDDR6)` —— “严禁跑 70B+ 主力大模型，专攻网关/重排/视觉小模型与 3D 渲染”**：
   - `L40S` 没有 NVLink（仅靠 `64 GB/s` PCIe 互联）且显存带宽仅 `864 GB/s`（不到 H200 的 `1/5`），跑自回归 Decode 极度受限于访存带宽；但它单卡便宜（`$1.15/hr`），非常适合跑 `#783` 网关语义缓存、`#804` `DocLayout-YOLO / 3B OCR` 视觉解析以及 `<14B` 独立小模型！

---

## 3. 企业多业务场景异构 GPU SKU 精准匹配架构图（Reference Architecture）

```mermaid
flowchart TD
    subgraph Workloads["1. 企业 AI 平台四大异构算力需求层级"]
        W1["层级 A: 边缘网关 / 语义缓存 / OCR 版面解析 (< 7B 模型)"]
        W2["层级 B: 单机超大显存闭环推理 (405B Dense / 671B MoE 单机部署)"]
        W3["层级 C: 主力大规模 PD 分离推理与后训练共池 (100 - 512+ 卡)"]
        W4["层级 D: 超高密度千 QPS 旗舰推理工厂 (追求最低 $/1M Tokens)"]
    end

    subgraph SKUs["2. 五大主流 GPU 硬件 SKU 物理水位与精准派单"]
        S1["NVIDIA L40S (48GB GDDR6 · 864 GB/s · PCIe)<br/>单价最低 ($1.15/hr) · 专职承载网关 Embedding/OCR (#783/#804)"]
        S2["AMD Instinct MI300X / MI325X (192–256GB HBM3e · 5.3–6.0 TB/s)<br/>单机 1.5TB–2.0TB 巨型显存 + SGLang/vLLM AITER 核<br/>64x MI325X = $460.8万 ($0.032/1M Tokens · 省 -53.5%)"]
        S3["NVIDIA H200 SXM (141GB HBM3e · 4.8 TB/s · NVLink 900 GB/s)<br/>全面淘汰 80GB H100 (单机 1,128GB 装下 671B + 1.83x 吞吐)<br/>80x H200 = $630.0万 (比 144x H100 净省 $361.5万!)"]
        S4["NVIDIA Blackwell B200 / GB200 (192GB HBM3e · 8.0 TB/s · NVFP4)<br/>原生 4.5–9.0 PFLOPS NVFP4 + 1.8 TB/s NVLink 5<br/>24x B200 = $273.6万 ($0.019/1M Tokens · 降本 -72.4% 总冠军!)"]
        W1 --> S1
        W2 --> S2
        W3 --> S3
        W4 --> S4
    end

    style S2 fill:#fef3c7,stroke:#d97706,stroke-width:2px
    style S3 fill:#eff6ff,stroke:#2563eb,stroke-width:2px
    style S4 fill:#ecfdf5,stroke:#059669,stroke-width:2px
```

---

## 4. 五大 GPU 硬件 SKU 物理参数与 `1,000 QPS`（`671B MoE`）3 年 TCO 决策矩阵

| 评估指标 | `NVIDIA L40S` (`48GB`) | `NVIDIA H100 SXM` (`80GB`) | `NVIDIA H200 SXM` (`141GB`) ✅ | `AMD MI325X` (`256GB`) ✅ | `NVIDIA Blackwell B200` (`192GB`) 🚀 |
|---|---|---|---|---|---|
| **单机 8 卡总显存 / 显存带宽** | `384 GB` / `864 GB/s` | `640 GB` / `3.35 TB/s` | **`1,128 GB` / `4.80 TB/s`** | **`2,048 GB` / `6.00 TB/s`** | **`1,536 GB` / `8.00 TB/s`** |
| **能否单机 8 卡装下 `671B FP8`** | ❌ 不能 | **❌ 不能（差 31GB 权重 + 无 KV 空间）** | **✅ 能（余 `457 GB` 跑大并发 KV）** | **✅ 能（余 `1,377 GB` 超大 KV 池）** | **✅ 能（`NVFP4` 下仅占 `376 GB`！）** |
| **单卡有效吞吐 (`Goodput tok/s`)** | `240`（仅限小模型） | `1,120 tok/s` | **`2,050 tok/s`（`1.83×` vs H100）** | **`2,280 tok/s`（`2.04×` vs H100）** | **`6,850 tok/s`（`6.12×` vs H100）** |
| **承载 `1,000 QPS` 所需卡数** | 不适用 | `144× H100`（18 台） | **`80× H200`（10 台）** | **`64× MI325X`（8 台）** | **`24× B200`（3 台）** |
| **3 年总拥有成本 (3-Yr TCO)** | N/A | `$991.5万` | **`$630.0万`（比 H100 省 `$361.5万`）** | **`$460.8万`（比 H100 省 `$530.7万`）** | **`$273.6万`（比 H100 省 `$717.9万 / -72.4%`）** |
| **每百万达标 Token 成本 (`$/1M`)** | N/A | `$0.068 / 1M` | **`$0.043 / 1M`** | **`$0.032 / 1M`** | **`$0.019 / 1M` 🏆** |

---

## 5. 生产落地核对清单（Pre-Production Solution Architect Checklist）

- [ ] **1. 新建大模型推理池全面停止采购 `80GB H100`，Hopper 代际统一锁定 `141GB H200`**：仅多付 `13.7%` 单卡成本即可跨过单机装下 `671B FP8` 的显存门槛并获得 `+43.3%` HBM 带宽，3 年净省 `-36.5%`。
- [ ] **2. 在单机大显存闭环场景积极引入 `AMD MI300X / MI325X + SGLang/vLLM AITER` 作为第二异构供应源**：利用单机 `1.5TB–2.0TB` HBM3e 跑长上下文或大 Batch Decode，打破单一供应商溢价并再省 `-26.9%`（vs H200）。
- [ ] **3. 具备 `≥60kW/柜` 液冷条件（`#802`）时优先采购 `Blackwell B200 / GB200`**：靠 `8.0 TB/s` 带宽与原生 `NVFP4` 将单 Token 成本压至 `$0.019/1M`。
