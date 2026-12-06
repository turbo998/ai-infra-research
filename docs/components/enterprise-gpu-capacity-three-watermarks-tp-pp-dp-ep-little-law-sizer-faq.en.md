# Enterprise 3-Watermark GPU Capacity Sizer (`Memory` × `HBM Bandwidth TPOT` × `Little's Law Concurrency`) & Parallelism (`TP / PP / DP / EP`) Master Guide (#801)

> **Language / 语言**: [简体中文](./enterprise-gpu-capacity-three-watermarks-tp-pp-dp-ep-little-law-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/gpu-capacity-three-watermarks-tp-pp-dp-ep-little-law-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-gpu-capacity-three-watermarks-tp-pp-dp-ep-little-law-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-gpu-capacity-three-watermarks-tp-pp-dp-ep-little-law-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_gpu_capacity_three_watermarks_tp_pp_dp_ep_little_law_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise 3-Watermark GPU Capacity Sizer & TP/PP/DP/EP Parallelism Selection Summary](../../assets/svg/enterprise-gpu-capacity-three-watermarks-tp-pp-dp-ep-little-law-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | Anti-Pattern A: Sizing by Static Weight Memory Only (`Watermark 1 Only` · `8× H200`) | Anti-Pattern B: Cross-Node `TP=16/32` on Sparse MoE (`AllReduce` Bottleneck) | Anti-Pattern C: Co-Located `PP=4 × TP=8` Pipeline Parallelism (`Micro-Batch Bubbles`) | Golden Pattern D: **3-Watermark $\max(N_{\text{mem}}, N_{\text{bw}}, N_{\text{comp}})$ + `PD Split × Attention DP × Expert EP`** ✅ |
|---|---|---|---|---|
| **Target Workload (`DeepSeek-671B FP8`)** | `300 QPS` (`8,192 in / 1,024 out`, `70%` prefix cache hit, `P99 TTFT ≤ 500ms`, `P99 TPOT ≤ 15.0ms`) | Same (attempts to reduce latency by running `TP=16` across 2 nodes over RDMA) | Same (attempts to shard 61 layers across 4 pipeline stages) | Same (jointly solves **Watermark 1: Memory**, **Watermark 2: HBM Bandwidth TPOT**, and **Watermark 3: Little's Law Concurrency & FLOPs**) |
| **Watermark ①: Memory Floor ($N_{\text{mem}}$)** | Counts only `671 GB` weights = **`8× H200`** (ignores `3,825` in-flight requests!) | `16× H200` | `32× H200` | Including `3,825` Little's Law in-flight requests (`400 GB` deduplicated MLA KV + `671 GB` weights + `15%` runtime) requires $N_{\text{mem}} = \mathbf{16\times\text{ H200}}$ |
| **Watermark ②: Bandwidth TPOT Floor ($N_{\text{bw}}$)** | `46.8 ms` TPOT ❌ (single node HBM bandwidth saturated at high batch) | `29.4 ms` TPOT ❌ (stalled on cross-node `TP AllReduce`) | `21.5 ms` TPOT ❌ (pipeline bubbles) | Minimum replica size to hit `TPOT ≤ 15ms` under high batch is $N_{\text{bw}} = \mathbf{16\times\text{ H200}}$ (`EP=16` achieves **`12.4 ms` TPOT**) |
| **Watermark ③: Concurrency & FLOPs ($N_{\text{comp}}$)** | Collapses immediately (`TTFT > 14,200 ms` ❌) under `737.3K tok/s` net Prefill load | Requires **`96× H200` (`$7.56M`)** due to `42%` cross-node TP efficiency | Requires **`72× H200` (`$5.67M`)** | **`16× H200` Prefill + `32× H200` Decode (`2× EP=16` pools) = $N_{\text{comp}} = \mathbf{48\times\text{ H200}}$ (`$3.78M`, `-50.0%` vs. Cross-Node TP)** |

---

## 2. Core Architectural Deep Dive: Exact 3-Watermark Hand-Calculation & `TP / PP / DP / EP` Selection Rules

### Q1: How do you hand-calculate all Three Physical Watermarks using Little's Law?
1. **Little's Law In-Flight Concurrency ($C_{\text{active}} = \lambda \cdot W$)**:
   At $\lambda = 300\text{ QPS}$, average request residency time is $W = \text{TTFT} + L_{\text{out}} \cdot \text{TPOT} = 0.35\text{s} + 1,024 \times 0.0124\text{s} = \mathbf{12.75\text{s}}$, yielding:
   $$C_{\text{active}} = 300 \times 12.75 = \mathbf{3,825\text{ concurrent active requests}}$$
2. **Three Watermarks for `671B MoE (FP8)` at `300 QPS`**:
   - **Watermark ① ($N_{\text{mem}} = 16\text{ H200s}$)**: `671 GB` weights + `400 GB` prefix-deduplicated MLA KV Cache (`1,210 GB` without prefix dedup) + `15%` activation/NCCL buffer.
   - **Watermark ② ($N_{\text{bw}} = 16\text{ H200s}$ per replica)**: At high concurrency, all `256` routed experts are touched per step; sharding experts across `EP=16` (`2` nodes) cuts per-GPU HBM weight + KV read time to **`12.4 ms` (`≤ 15.0 ms`)**.
   - **Watermark ③ ($N_{\text{comp}} = 48\text{ H200s}$ total fleet)**: Net Prefill token rate $300 \times 8,192 \times (1 - 0.70) = \mathbf{737,280\text{ tok/s}}$ requires **`16× H200` (`16P`)**, while `3,825` concurrent Decode streams require **`2` replicas of `EP=16` = `32× H200` (`32D`)**, giving $N_{\text{final}} = \max(16, 16, 48) = \mathbf{48\times\text{ H200}}$ (`$3.78M` 3-yr TCO).

---

## 3. Quantitative Decision Matrix Across Model Families (`300 QPS` · `8K in / 1K out`)

| Model Family (`FP8`) | Watermark ① ($N_{\text{mem}}$) | Watermark ② ($N_{\text{bw}}$) | Final Fleet ($N_{\text{final}}$) | Optimal Parallelism Recipe (`TP × PP × DP × EP`) | `P99 TTFT` / `TPOT` & 3-Yr TCO |
|---|---|---|---|---|---|
| **`70B Dense` (`GQA-8`)** | `8× H200` | `4× H200` (`TP=4`) | **`32× H200` (`12P:20D`)** | **Intra-Node `TP=4` × `DP=8` Replicas** | `210ms` / `9.4ms` · **`$2.52M`** |
| **`405B Dense` (`GQA-8`)** | `16× H200` | `16× H200` | **`96× H200` (`32P:64D`)** | **Intra-Node `TP=8` (NVLink) × Inter-Node `PP=2` (RDMA) × `DP=6`** | `420ms` / `14.6ms` · **`$7.56M`** |
| **`671B Sparse MoE` (`MLA`)** | `16× H200` | `16× H200` (`EP=16`) | **`48× H200` (`16P:32D`)** ✅ | **PD Split + `Attention DP=16` × `Expert EP=16` (2 Decode Pools)** | **`350ms` / `12.4ms` · `$3.78M` ✅** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Always Size by $\max(N_{\text{mem}}, N_{\text{bw}}, N_{\text{comp}})$ Using Little's Law ($C = \lambda \cdot W$)**: Never size production clusters by static model weight footprint alone.
- [ ] **2. Pin `TP` Strictly Inside Intra-Node `NVLink` (`TP ≤ 8`)**: Use `PP` across nodes for `405B` dense models and `Attention DP + Expert EP` across nodes for `671B` MoE models.
- [ ] **3. Reserve `10%–12%` HBM Headroom (`gpu_memory_utilization = 0.88–0.90`)**: Prevent CUDA Graph and NCCL buffer OOMs during traffic bursts.
