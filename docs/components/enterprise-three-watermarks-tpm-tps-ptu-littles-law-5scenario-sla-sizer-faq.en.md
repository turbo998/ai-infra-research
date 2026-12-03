# Enterprise LLM GPU Capacity Sizer Bible: Three-Watermark Formulas (Memory / Bandwidth / Compute), `TPM/TPS/PTU` Conversion, `Little's Law` Concurrency & 5-Scenario `SLA (TTFT / TPOT / ITL / E2EL / Goodput)` Guide (`#743`)

> **Language / 语言**: [简体中文](./enterprise-three-watermarks-tpm-tps-ptu-littles-law-5scenario-sla-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/three-watermarks-tpm-tps-ptu-littles-law-5scenario-sla-lab.html) · [🧮 Interactive HTML Sizer](../reports/enterprise-three-watermarks-tpm-tps-ptu-littles-law-5scenario-sla-sizer.html) · [🃏 7-Card 4:5 Visual Deck](../reports/enterprise-three-watermarks-tpm-tps-ptu-littles-law-5scenario-sla-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_three_watermarks_tpm_tps_ptu_littles_law_5scenario_sla_sizer/run.py)

![Three Watermarks GPU Sizer, TPM/TPS/PTU & Little's Law 5-Scenario SLA Summary](../../assets/svg/enterprise-three-watermarks-tpm-tps-ptu-littles-law-5scenario-sla-sizer-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

When sizing an enterprise AI platform across **5 concurrent production workloads (`320 RPS` total peak)**, Cloud & AI Solution Architects must apply the **Three-Watermark GPU Sizing Law** and **`Little's Law`**:

1. **The Three GPU Watermarks ($N_{\text{GPU}} = \max(N_{\text{mem}}, N_{\text{bw}}, N_{\text{compute}})$)**:
   - **Watermark ① (HBM Memory Capacity $N_{\text{mem}}$)**: Model weights + `Little's Law` active `KV Cache` + activation/graph buffers, divided by **`0.85` (`15%` safety headroom)**.
   - **Watermark ② (Decode HBM Bandwidth $N_{\text{bw}}$)**: Active weights + active batch KV read per step divided by effective HBM bandwidth must stay $\le \text{TPOT}_{\text{SLA}}$.
   - **Watermark ③ (Prefill & Token Compute $N_{\text{compute}}$)**: Aggregate uncached input `TPS` and output `TPS` FLOPs divided by achieved GPU MFU.
2. **Why `Little's Law` ($B_{\text{active}} = \text{RPS} \times \text{E2EL}$) Exposes the Reasoning-Model Concurrency Trap**:
   - Although **Deep Reasoning (`CoT`)** accounts for only **`10.9%` of request arrivals (`35 RPS` out of `320 RPS`)**, its `2,400`-token output stretches $\text{E2EL}$ to **`43.98 s`**, consuming **`1,540` in-flight concurrency slots (`58.6%` of the entire cluster's `2,628` active sessions!)**.
3. **Production Outcome**: Consolidating the 5 workloads onto a **`40× H200` (`14P + 4 Flex + 22D`) lane-isolated PD pool with nocturnal `T+1` batch backfill** cuts GPU count by **`-61.5%` vs. siloed clusters (`104× H200`)** and saves **`$4.93M` (`-65.4%`) over 3 years vs. `805` Cloud PTUs**, achieving **`99.5%` `SLA Goodput`** at **`$0.058 / 1M Goodput Tokens`**.

---

## 🔍 2. Core Formulas & 5-Scenario `Little's Law` Breakdown

$$\text{E2EL}_i = \text{TTFT}_i + (L_{\text{out},i} - 1) \times \text{TPOT}_i, \qquad B_{\text{active},i} = \text{RPS}_i \times \text{E2EL}_i$$

| Workload Scenario | Peak `RPS` | Avg Input $\bar{L}_{\text{in}}$ | Avg Output $\bar{L}_{\text{out}}$ | `P99 TTFT` SLA | `P99 TPOT / ITL` SLA | Request `E2EL` | Active Slots $B_{\text{active}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Real-Time Voice Agent** | `45 RPS` | `1,200` | `120` | `≤ 220 ms` | `≤ 18 ms` (`ITL`) | `2.36 s` | `106` (`4.0%`) |
| **2. IDE Code Completion (FIM)** | `120 RPS` | `2,048` | `96` | `≤ 140 ms` | `≤ 10 ms` | `1.09 s` | `131` (`5.0%`) |
| **3. Enterprise Knowledge RAG** | `95 RPS` | `8,192` | `450` | `≤ 500 ms` | `≤ 20 ms` | `9.48 s` | `901` (`34.3%`) |
| **4. Deep Reasoning (`CoT`)** | `35 RPS` | `6,144` | **`2,400`** | `≤ 800 ms` | `≤ 18 ms` | **`43.98 s` ⚠️** | **`1,540` (`58.6%`!)** |
| **5. Async `T+1` Document Batch** | `25 RPS` *(off-peak)* | `12,288` | `600` | `≤ 15,000 ms` | N/A | `≤ 180 s` | Nocturnal Backfill (`0` peak) |

---

## 📊 3. Quantitative 4-Option Capacity & 3-Year TCO Matrix

| Metric | 1. Siloed Per-Dept Clusters<br>(`5` Isolated Pools · `104× H200`) | 2. 100%-Peak Cloud `PTU`<br>(`805 PTUs` @ $W_{\text{out}}=4.0$) | 3. Unisolated Shared Queue<br>(`64× H200` FIFO Colocated) | 4. Three-Watermark Consolidated PD<br>**(`40× H200` + Lane QoS + `T+1` Backfill)** |
| :--- | :---: | :---: | :---: | :---: |
| **Provisioned Capacity** | `104× H200` | `805 PTUs` | `64× H200` | **`40× H200` (`N_mem=36, N_bw=32, N_comp=40`)** |
| **24-Hour Fleet Utilization** | `28.4%` | `34.6%` | `61.2%` | **`89.4%` (with nocturnal batch backfill)** |
| **Interactive `P99 TTFT`** | `310 ms` ✅ | `380 ms` ✅ | `2,450 ms` ❌ *(CoT HOL block)* | **`285 ms` ✅** |
| **Streaming `P99 TPOT / ITL`** | `15.2 ms` ✅ | `16.5 ms` ⚠️ | `48.6 ms` ❌ | **`14.8 ms` ✅** |
| **Multi-Scenario `SLA Goodput`** | `96.8%` | `94.2%` | `46.5%` ❌ | **`99.5%` (`+53.0 pts` vs. FIFO)** |
| **3-Year Total Cost (`3-Yr TCO`)** | `$6,785,376` | `$7,534,800` | `$4,175,616` | **`$2,609,760` (Saves `$4.18M` vs. Silo / `$4.93M` vs. PTU)** |
| **Effective `$/1M Goodput Tokens`** | `$0.151 / 1M` | `$0.172 / 1M` | `$0.198 / 1M` | **`$0.058 / 1M Goodput Tokens` (`-66.3%`)** |

---

## ✅ 4. Pre-Production Architect Checklist

- [ ] **Always compute all 3 watermarks (`max(N_mem/0.85, N_bw, N_compute)`)**.
- [ ] **Size active KV slots via `Little's Law` ($B_{\text{active}} = \text{RPS} \times \text{E2EL}$)** and isolate long-output `CoT` into its own Decode lane.
- [ ] **Apply $W_{\text{out}} = 4.0$ when converting Output TPM into Cloud `PTU` reservations**.
- [ ] **Backfill off-peak `T+1` batch jobs when online `KV Cache` utilization is `<65%`**.
