# Enterprise Heterogeneous GPU SKU Selection & Normalized Token FinOps Sizer Guide: `NVIDIA L40S` vs. `H100` vs. `H200` vs. `Blackwell B200` vs. `AMD MI300X / MI325X` (#811)

> **Language / 语言**: [简体中文](./enterprise-gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_gpu_hardware_sku_h100_h200_b200_mi300x_mi325x_l40s_tco_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise Heterogeneous GPU SKU Selection L40S vs H100 vs H200 vs Blackwell B200 vs AMD MI300X/MI325X Sizer Summary](../../assets/svg/enterprise-gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | `NVIDIA L40S` (`48GB GDDR6` · PCIe Only) | `NVIDIA H100 SXM` (`80GB HBM3` · `3.35 TB/s`) | `NVIDIA H200 SXM` (`141GB HBM3e` · `4.8 TB/s`) ✅ | `AMD Instinct MI300X / MI325X` (`192 / 256GB HBM3e` · `5.3–6.0 TB/s`) ✅ | `NVIDIA Blackwell B200` (`192GB HBM3e` · `8.0 TB/s` · `NVFP4`) 🚀 |
|---|---|---|---|---|---|
| **Per-GPU / 8-GPU Node VRAM** | `48 GB` / `384 GB` | `80 GB` / `640 GB` (**OOMs on single-node `671B FP8`!**) | **`141 GB` / `1,128 GB`** (fits `671B FP8` + `457 GB` KV on 1 node) | **`192–256 GB` / `1,536–2,048 GB`** (highest single-node VRAM) | **`192 GB` / `1,536 GB`** (`3,072 GB` effective under `NVFP4`) |
| **Memory Bandwidth & Scale-Up** | `864 GB/s` / PCIe `64 GB/s` | `3.35 TB/s` / NVLink `900 GB/s` | **`4.80 TB/s` (`+43.3%`)** / NVLink `900 GB/s` | **`5.30–6.00 TB/s`** / Infinity Fabric `896 GB/s` | **`8.00 TB/s` (`+66.7%`)** / NVLink 5 `1.8 TB/s` |
| **SLA Goodput per GPU (`671B`)** | N/A (`≤14B` only) | `1,120 tok/s/GPU` (penalized by 2-node split) | **`2,050 tok/s/GPU` (`1.83×` vs. H100)** | **`2,280 tok/s/GPU` (`2.04×` vs. H100)** | **`6,850 tok/s/GPU` (`3.34×` vs. H200, `6.12×` vs. H100)** |
| **Fleet Required (`1,000 QPS`)** | N/A | **`144× H100` (18 nodes)** | **`80× H200` (10 nodes · `-44.4%` GPUs)** | **`64× MI325X` (8 nodes)** | **`24× B200` (3 nodes)** |
| **3-Year All-In TCO (`1,000 QPS`)** | `$1.15/hr` (edge/gateway) | `$2.62/hr` · **`$9.92M`** | `$2.98/hr` · **`$6.30M` (Saves `$3.62M / -36.5%`)** | `$2.74/hr` · **`$4.61M` (Saves `$5.31M / -53.5%`)** | `$4.34/hr` · **`$2.74M` (Saves `$7.18M / -72.4%`)** |
| **Normalized Cost per 1M Tokens** | `$0.045/1M` (`<14B` models) | `$0.068 / 1M` ❌ | **`$0.043 / 1M` ✅** | **`$0.032 / 1M` ✅** | **`$0.019 / 1M` 🚀 (Overall Winner)** |

---

## 2. Core Architectural Deep Dive: Why `H200` Beats `H100` by `-36.5%` TCO & Where `AMD MI325X` and `Blackwell B200` Win

### Q1: Why does `H200` (`$2.98/hr`) cost `36.5%` less than `H100` (`$2.62/hr`) for `70B–671B` LLM serving?
An `8× H100` node has only `640 GB` HBM3 — 31 GB short of holding `DeepSeek-671B FP8` (`671 GB`) weights alone, forcing a multi-node split across `16× H100` per replica. An `8× H200` node provides **`1,128 GB` HBM3e (`+76.3%` capacity)** and **`4.8 TB/s` bandwidth (`+43.3%`)**, fitting the entire `671B` model on a single node with `457 GB` free for KV Cache — lifting per-GPU SLA Goodput **`1.83×` (`2,050` vs. `1,120 tok/s`)** and cutting `1,000 QPS` 3-year TCO from `$9.92M` (`144× H100`) to **`$6.30M` (`80× H200`)**.

### Q2: How do `AMD Instinct MI300X / MI325X` and `NVIDIA Blackwell B200` change the multi-vendor FinOps equation?
- **`AMD MI300X (192GB) / MI325X (256GB)` (`$0.032/1M` tokens)**: Delivers **`1.5 TB – 2.0 TB` of HBM3e per 8-GPU server** at a lower hourly rate (`$2.74/hr`), allowing `64× MI325X` (`$4.61M`) with `SGLang / vLLM AITER` ROCm kernels to outperform `80× H200` (`$6.30M`) on memory-bound single-node workloads.
- **`Blackwell B200 (192GB, 8.0 TB/s, Native NVFP4)` (`$0.019/1M` tokens)**: Delivers `6,850 tok/s/GPU` (`3.34×` H200), serving `1,000 QPS` on just **`24× B200` (`$2.74M`, saving `$7.18M / -72.4%` vs. `H100`)**.

---

## 3. Quantitative Decision Matrix (`1,000 QPS` · `8K in / 512 out` Production Fleet)

| Metric | `L40S (48GB)` | `H100 SXM (80GB)` | `H200 SXM (141GB)` ✅ | `AMD MI325X (256GB)` ✅ | `Blackwell B200 (192GB)` 🚀 |
|---|---|---|---|---|---|
| **8-GPU Node VRAM / Bandwidth** | `384 GB` / `864 GB/s` | `640 GB` / `3.35 TB/s` | **`1,128 GB` / `4.80 TB/s`** | **`2,048 GB` / `6.00 TB/s`** | **`1,536 GB` / `8.00 TB/s`** |
| **Fits `671B FP8` on 1 Node?** | No ❌ | No ❌ (`640 < 671 GB`) | **Yes ✅ (`+457 GB` KV)** | **Yes ✅ (`+1,377 GB` KV)** | **Yes ✅ (`376 GB` in `NVFP4`)** |
| **Goodput (`tok/s/GPU`)** | `240` (`<14B` only) | `1,120` | **`2,050` (`1.83×`)** | **`2,280` (`2.04×`)** | **`6,850` (`6.12×`)** |
| **Fleet & 3-Year TCO (`1,000 QPS`)** | Edge/Gateway Only | `144× H100` (`$9.92M`) | **`80× H200` (`$6.30M`)** | **`64× MI325X` (`$4.61M`)** | **`24× B200` (`$2.74M` · `-72.4%`)** |
| **Blended Cost (`$/1M Tokens`)** | `$0.045/1M` (`<14B`) | `$0.068 / 1M` | **`$0.043 / 1M`** | **`$0.032 / 1M`** | **`$0.019 / 1M` 🏆** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Never Procure `80GB H100` for `70B–671B` Long-Context Serving When `141GB H200` or `B200` Is Available**: Avoid the 2-node weight-splitting penalty.
- [ ] **2. Qualify `AMD MI300X / MI325X` with `vLLM / SGLang (ROCm AITER)` as a Second-Source Pool for Single-Node High-Memory Serving**: Capture `-26.9%` lower TCO than H200 on memory-capacity-bound workloads.
- [ ] **3. Restrict `L40S` Strictly to `<14B` Models, OCR/Embedding Gateways, and Graphics/3D Workloads**: Never run multi-GPU `TP` over `L40S` PCIe links.
