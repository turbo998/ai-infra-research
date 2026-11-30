# Milestone `#685 🏆`: Enterprise Multi-Workload AI Platform Capacity Master Blueprint (`QPS ↔ TPM ↔ TPS ↔ PTU ↔ GPU` Three-Watermark & Little's Law Sizer Across 5 Scenarios + Cloud `PAYGO/PTU` vs. Self-Hosted `K8s/Dynamo` 3-Year TCO Crossover)

> **Language / 语言**: [简体中文](./enterprise-milestone-685-tpm-tps-ptu-gpu-5scenario-sla-tco-crossover-sizer-faq.md) | **English** · [📱 Open Interactive H5 Study Lab](../h5/milestone-685-tpm-tps-ptu-gpu-5scenario-sla-tco-crossover-lab.html) · [🧮 Open Interactive HTML Sizer](../reports/enterprise-milestone-685-tpm-tps-ptu-gpu-5scenario-sla-tco-crossover-sizer.html) · [🃏 7-Card 4:5 Visual Benchmark Deck](../reports/enterprise-milestone-685-tpm-tps-ptu-gpu-5scenario-sla-tco-crossover-sizer-cards.html)

---

## Executive Summary Card (3-Minute Read)

| Dimension | Scheme A: Siloed Per-BU Clusters (Colocated vLLM + Dedicated Batch Pool) | Scheme B: Shared Monolithic K8s Pool (Colocated Continuous Batching + Naive RR) | Scheme C (`#685` Recommended): Unified Disaggregated Platform (`16P` Preemptive Prefill + `12 Fast-D / 20 High-Batch-D` Decode + Nightly `30B` Batch Harvest) | Architectural & FinOps Impact |
| :--- | :--- | :--- | :--- | :--- |
| **Workload (`370 QPS` Daytime Peak + `30B Tokens/Night` Batch)** | 5 isolated BU clusters sized independently for peak (`+24` dedicated batch GPUs) | Single colocated pool sharing all workloads | **Shared Preemptive Prefill (`16× H200`) + Dual-Tier Decode (`32× H200`) + Nightly Harvest of `40` Daytime GPUs for `30B` Batch (`0` Batch CapEx)** | **Eliminates BU silo fragmentation & nighttime idle waste** |
| **Total GPU Fleet (`NVIDIA H200 141GB`)** | **`128 GPUs`** (`52P + 52D + 24 Batch`) | `80 GPUs` (`40P + 40D` colocated eq.) | **`48 GPUs` (`16P + 12 Fast-D + 20 High-Batch-D`)** | **`-62.5%` fewer GPUs (saves `80× H200`)** |
| **Little's Law In-Flight Streams & Active KV HBM** | `10,090.6 GB` uncompressed BF16 KV across fragmented silos | Shared pool, but only `38.0%` prefix hit rate | **`2,235.6` concurrent streams, `3,807.8 GB` FP8 KV, `87.2%` prefix-tree hit rate** | **`25 QPS` `<think>` reasoning holds `1,198.8` streams (`50%` of total KV!)** |
| **P99 Latency Across Scenarios (`Voice / Code / RAG / <think>`)** | Voice `420ms` / RAG `2,140ms` / `<think>` TPOT `36.8ms` | **Voice P99 TTFT explodes to `690ms` (`3.8×` over `180ms` SLA!)** | **Voice `138ms / 9.4ms` · Code `164ms / 6.8ms` · RAG `385ms / 13.6ms` · `<think>` `640ms / 13.2ms`** | **100% of 5 scenario P99 SLAs met (`99.6%` Goodput)** |
| **Annual TCO & 3-Year TCO** | `$2,686,976/yr` (`$8.06M` 3-Yr; Pure Cloud `779 PTUs` + Batch = **`$4.13M/yr`**) | `$1,754,144/yr` (`$5.26M` 3-Yr) | **`$1,082,400/yr` (`$3.25M` 3-Yr, `$0.058 / 1M Weighted Tokens`)** | **Saves `$1.60M/yr` (`$4.81M` 3-Yr) vs. Scheme A & `$3.05M/yr` (`$9.14M` 3-Yr / `-73.8%`) vs. Pure Cloud PTU** |

![Milestone #685 5-Scenario Sizing & 3-Year TCO Crossover Architecture](../../assets/svg/enterprise-milestone-685-tpm-tps-ptu-gpu-5scenario-sla-tco-crossover-faq-summary.svg)

---

## Deep-Dive Architecture Q&A

### Q1: Why Does Sizing GPU Clusters by "Total QPS" or "Monthly Token Volume" Always Fail in Production? How Do `Little's Law` and the `Three-Watermark Equations` Connect `QPS ↔ TPS ↔ TPM ↔ PTU ↔ GPU`?

**A: Because in autoregressive LLM serving, Prefill compute scales with *uncached input tokens per second*, whereas Decode HBM bandwidth and KV Cache capacity scale with *simultaneous in-flight streams residing in HBM ($N_{\text{concurrent}}$)*!**

Consider our 10,000-employee enterprise portfolio (`370 QPS` daytime peak):
- **Scenario 2 (`IDE Coding Copilot FIM`)**: Peaks at **`180 QPS`** (`48.6%` of total daytime requests), but generates short $L_{\text{out}} = 64$ token completions with $T_{\text{E2EL}} = 0.60\text{ s}$. By Little's Law:
  $$N_{\text{concurrent, S2}} = \text{QPS} \times T_{\text{E2EL}} = 180 \times 0.60 = \mathbf{108.0\text{ in-flight streams}} \implies \mathbf{140.95\text{ GB FP8 KV}}$$
- **Scenario 4 (`Agentic Hybrid <think> Reasoning`)**: Peaks at only **`25 QPS`** (`7.2×` lower QPS than coding), but generates $L_{\text{out}} = 3,584$ reasoning + synthesis tokens with $T_{\text{E2EL}} = 47.95\text{ s}$:
  $$N_{\text{concurrent, S4}} = 25 \times 47.95 = \mathbf{1,198.8\text{ in-flight streams}} \implies \mathbf{1,899.35\text{ GB FP8 KV}}$$
  **A `25 QPS` reasoning workload consumes `13.5×` more active KV Cache HBM than a `180 QPS` coding workload (`50.0%` of the entire enterprise KV pool)!**

#### 📐 The 4-Step Closed-Form Sizing Equations (`#685` Standard)

1. **Single-Stream Velocity ($v_{\text{stream}}$) vs. Cluster `TPS` vs. Weighted `TPM / PTU`**:
   $$v_{\text{stream}} = \frac{1,000}{\text{TPOT}_{\text{ms}}}\ (\text{tok/s/req}), \qquad \text{TPS}_{\text{in}} = \text{QPS} \cdot L_{\text{in}}, \qquad \text{TPS}_{\text{out}} = \text{QPS} \cdot L_{\text{out}}$$
   $$\text{TPM}_{\text{WCU}} = 60 \cdot (\text{TPS}_{\text{in}} + 4 \cdot \text{TPS}_{\text{out}}), \qquad \text{PTU}_{\text{cloud}} = \left\lceil \frac{\text{TPM}_{\text{WCU}}}{300,000} \right\rceil$$
2. **Watermark 1 (HBM Capacity Watermark $G_{\text{mem}}$)**:
   $$N_{\text{concurrent}} = \text{QPS} \cdot \left(\frac{\text{TTFT}_{\text{ms}} + L_{\text{out}} \cdot \text{TPOT}_{\text{ms}}}{1,000}\right), \qquad M_{\text{KV,total}} = N_{\text{concurrent}} \cdot \left(L_{\text{in}} + \frac{L_{\text{out}}}{2}\right) \cdot \text{KV}_{\text{bytes/tok}} \cdot (1 + \alpha_{\text{frag}})$$
3. **Watermark 2 (Decode HBM Bandwidth & `TPOT` Roofline Watermark $G_{\text{bw}}$)**:
   $$t_{\text{step}}(B) = \frac{M_{\text{weights}} + B \cdot \bar{S} \cdot \text{KV}_{\text{bytes}}}{\text{TP} \cdot \text{BW}_{\text{HBM,eff}}} + t_{\text{comm}} \le \frac{\text{TPOT}_{\text{SLA}}}{\tau_{\text{spec}}}$$
4. **Watermark 3 (Prefill Compute & Kingman `M/G/c` Tail Queueing Watermark $G_{\text{compute}}$)**:
   $$G_{\text{prefill}} = \left\lceil \frac{\sum_i \text{QPS}_i \cdot 2 \cdot P_{\text{active}} \cdot (L_{\text{in},i} - h_{\text{prefix},i} \cdot L_{\text{shared},i})}{\text{TFLOPS}_{\text{FP8,eff}} \cdot \rho_{\text{max}}\ (0.72)} \right\rceil$$

---

### Q2: How Do the 5 Enterprise Workload Archetypes Map to SLA Benchmarks, `PTU` Equivalents, Little's Law Concurrency, and Optimal Parallelism?

| Scenario & QoS Class | Peak QPS ($L_{\text{in}} / L_{\text{out}}$) | Stream Speed ($1/\text{TPOT}$) | Weighted `WCU TPM` (`PTUs`) | Little's Law Streams ($N_{\text{conc}}$) | Active FP8 KV (`GB`) | P99 SLA Target (`TTFT / TPOT / E2EL`) | `#685` Measured P99 (`TTFT / TPOT`) | Optimal Disaggregated & Parallel Topology |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`S1` Real-Time Voice (`P0`)** | `45 QPS` (`1,536 / 96`) | **`106.4 tok/s`** | `5.19M WCU/m` (`18 PTU`) | `46.8` (`1.04s`) | `11.76 GB` | `≤180ms` / `≤12ms` / `≤1.35s` | **`138ms / 9.4ms`** ✅ | `TP=4` NVLink + `1P:1D` + **Fast-D Pool ($B \le 24$) + `EAGLE-3` ($\tau=2.8$)** |
| **`S2` IDE Coding FIM (`P0`)** | `180 QPS` (`8,192 / 64`) | **`147.1 tok/s`** | `91.23M WCU/m` (`305 PTU`) | `108.0` (`0.60s`) | `140.95 GB` | `≤220ms` / `≤8.5ms` / `≤0.78s` | **`164ms / 6.8ms`** ✅ | `2P:1D` + **Prefix-Tree Affinity (`88%` hit) + `PLD + EAGLE-3` ($\tau=3.4$)** |
| **`S3` Enterprise RAG (`P1`)** | `120 QPS` (`12,288 / 512`) | **`73.5 tok/s`** | `103.23M WCU/m` (`345 PTU`) | `882.0` (`7.35s`) | `1,755.73 GB` | `≤650ms` / `≤18ms` / `≤9.85s` | **`385ms / 13.6ms`** ✅ | `1P:2D` + **`LMCache/Mooncake` + `CacheBlend` (`85%` hit) + `FP8 KV`** |
| **`S4` `<think>` Agent (`P1`)** | `25 QPS` (`8,192 / 3,584`) | **`75.8 tok/s`** | `33.81M WCU/m` (`113 PTU`) | **`1,198.8` (`47.95s`)** | **`1,899.35 GB`** | `≤1,200ms` / `≤16ms` / `≤58.6s` | **`640ms / 13.2ms`** ✅ | `1P:6D` + **Entropy `<EOS_THINK>` + `CoW Best-of-N` + Async Tool KV Swap** |
| **`S5` Nightly `30B` Batch (`P2`)** | `130.2 QPS` (`6,144 / 1,856`) | `35.2 tok/s` | `106.00M WCU/m` (`354 PTU`) | `7,409.7` (`56.91s`) | `8,315.65 GB` (waved) | `Finish ≤8.0h` | **`6.4 Hours`** ✅ | **Harvests `40` Daytime GPUs (`22:00–06:00`) → `0` Dedicated Batch GPUs!** |

---

### Q3: Where Are the Exact 3-Year TCO Crossover Thresholds Between `Serverless PAYGO`, `Azure Reserved PTU`, and `Self-Hosted K8s/AKS + Dynamo/SGLang`?

| Deployment Stage & Daily Weighted Volume | Effective Cluster Duty Cycle | Option 1: `Serverless PAYGO` Annual Cost | Option 2: `Hybrid PTU (70% Base + 30% PAYGO)` Annual Cost | Option 3: `Self-Hosted K8s/AKS + Dynamo/SGLang` Annual Cost (incl. SRE & Power) | Solution Architect Recommendation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 1: Pilot (`0.8B WCU / day`)** | `~8.0%` | **`$189,800 / yr` ✅** | `$360,000 / yr` | `$410,688 / yr` | **Choose `Serverless PAYGO`**: Zero idle floor beats fixed GPU/PTU commitments |
| **Stage 2: Production Ramp (`3.5B WCU / day`)** | `~22.0%` | `$830,375 / yr` | **`$612,000 / yr` ✅** | `$662,592 / yr` | **Choose `70% Reserved PTU + 30% PAYGO`**: Predictable latency without SRE staffing overhead |
| **Stage 3: TCO Crossover (`8.5B WCU / day`)** | **`~32.0%` (Crossover!)** | `$2,016,625 / yr` | `$1,140,000 / yr` | **`$914,496 / yr` ✅** | **Crosses `8.5B WCU/day` (`32%` duty): Transition core baseline to self-hosted PD cluster** |
| **Stage 4: Enterprise Scale (`51.2B WCU / day` · `#685`)** | **`68.5%` (w/ Nightly 30B Batch)** | `$12,147,200 / yr` | `$4,128,000 / yr` | **`$1,082,400 / yr` ✅** | **Choose `#685` Unified `48× H200` + Nightly Harvest: Saves `-73.8%` (`$3.05M/yr` / `$9.14M` 3-Yr) vs. PTU** |

---

## Pre-Production Checklist

- [ ] **Little's Law Concurrency Accounting**: Size Decode KV pools by $N_{\text{concurrent}, i} = \text{QPS}_i \times T_{\text{E2EL}, i}$ rather than raw QPS.
- [ ] **512-Token Preemptive Prefill + Two-Tier Decode Isolation**: Isolate `P0` low-TPOT workloads (`Fast-D Pool`, $B \le 24$) from `P1` long-context/reasoning workloads (`High-Batch-D Pool`).
- [ ] **Nightly Idle GPU Harvesting (`22:00–06:00`)**: Use KEDA cron scalers to repurpose `40` daytime H200 GPUs into prefix-sorted batch workers overnight (`6.4h` completion for `30B` tokens, saving `24` dedicated H200 GPUs).
- [ ] **Reproducibility**: Run `python experiments/enterprise_milestone_685_tpm_tps_ptu_gpu_5scenario_sla_tco_crossover_sizer/run.py` to verify all metrics in `results.json`.
