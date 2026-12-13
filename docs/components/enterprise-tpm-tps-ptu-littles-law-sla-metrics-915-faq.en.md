# 🏆 `530th` Interactive H5 Lab Milestone: Enterprise `TPM / TPS / QPS / PTU` Conversion, `Little's Law` Active Concurrency & Five-Scenario User SLA Metrics (`TTFT / TPOT / ITL / E2EL / Goodput / $/1M Tokens`) Bible (`#915`)

> 🌐 **Language**: **[简体中文 (`enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-faq.md`)](enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`🏆 #530 Milestone`)**: **[Open TPM/TPS/PTU Conversion, Little's Law Concurrency & Five-Scenario SLA Interactive H5 Lab](../h5/tpm-tps-ptu-littles-law-sla-915-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-sizer.html](../reports/enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-cards.html](../reports/enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-cards.html)**
> 🔗 **Related Deep Dives**: [Three-Watermark GPU Sizer (`#914`)](enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq.en.md) · [H5 Academy Chapters 01 & 02](../h5-academy/01-metrics-lifecycle.html)

![Enterprise TPM TPS PTU Conversion & Little's Law SLA Metrics Summary](../../assets/svg/enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Exact Conversion Equations Across `Single-Stream TPS`, `System TPS`, `Cluster TPM` & Cloud `PTU`**:
   - **Single-Stream Generation Speed (`TPS_stream`)**: $\text{TPS}_{\text{stream}} = \frac{1000}{\text{TPOT (ms)}}$ (`10 ms TPOT = 100 tok/s/user`).
   - **Cluster Throughput (`System TPS & TPM`)**: $\text{TPM}_{\text{in}} = 60 \times \text{QPS} \times S_{\text{in}}$, $\text{TPM}_{\text{out}} = 60 \times \text{QPS} \times S_{\text{out}}$. At `300 QPS @ 4K in / 512 out`, the cluster processes **`73.73M Input TPM + 9.22M Output TPM = 82.94M Total TPM`**.
   - **Weighted Cloud `PTU` Formula**: Because autoregressive output tokens are memory-bandwidth-bound, cloud providers weight **`1 Output Token = 3×–4× Input Tokens`** while discounting cached prefix tokens by **`50%–100%`**:
     $$\text{TPM}_{\text{PTU\_equiv}} = 60 \times \text{QPS} \times \left[ S_{\text{in}} \times (1 - 0.5 r_{\text{hit}}) + 4 \times S_{\text{out}} \right]$$
2. **Deriving Active GPU Concurrency ($B_{\text{active}}$) from Business `QPS` via `Little's Law`**:
   - $\text{E2EL (s)} = \frac{\text{TTFT} + \text{TPOT} \times (S_{\text{out}} - 1)}{1000}$ and $\boxed{B_{\text{active}} = \text{QPS} \times \text{E2EL}}$.
   - At `300 QPS` with $\text{E2EL} = 5.33\text{ s}$, GPU HBM must hold **`1,599` active sequences simultaneously** (`5.33×` higher than `QPS`). Moving from `0.25 s` code completion to `42 s` Reasoning CoT multiplies active KV slots by **`168×`** at the exact same QPS!
3. **Why `P99 ITL` and `Goodput` Govern True Token Economics (`$0.068 → $0.024 / 1M Effective Tokens`)**:
   - Enforcing an `88%` HBM admission gate, PD disaggregation, and instant client-disconnect cancellation lifts SLA **Goodput from `48.0%` to `99.6%`**, shrinking a `300 QPS` cluster from `72× H200` (`$5.18M`) to **`28× H200` (`$2.02M`, saving `$3.16M / -61.1%`)**.

| Scenario | Typical `S_in / S_out` | `P99 TTFT` Redline | `P99 ITL` Redline | Typical `E2EL` | `B_active` at `100 QPS` | Primary Architectural Lever |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Real-Time Voice Agent** | `1,024 / 96` | **`<= 280 ms`** | **`<= 14 ms`** | `~1.2 s` | `120` | Dual-brain Thinker-Talker PD + Prefix Cache |
| **2. IDE Code Completion (FIM)** | `2,048 / 32` | **`<= 90 ms`** | **`<= 6 ms`** | `~0.25 s` | **`25`** | `50ms` keystroke debounce + `PLD` speculative decoding |
| **3. Enterprise RAG / Chat** | `8,192 / 512` | **`<= 650 ms`** | **`<= 18 ms`** | `~6.5 s` | `650` | PD Disaggregation + KV-aware routing + `FP8 KV` |
| **4. Deep Reasoning (`CoT`)** | `2,048 / 4,096` | `<= 1,500 ms` | **`<= 15 ms`** | **`~42.0 s`** | **`4,200` (`168×` FIM!)** | `DeepSeek MLA` + native `MTP` + `65/25/10` difficulty routing |
| **5. Offline Batch ETL** | `16,384 / 1,024` | `< 30,000 ms` | N/A | `~180.0 s` | Max batch | Off-peak tidal backfill for maximum `Tokens/s/GPU` |

---

## ✅ 2. Pre-Production Checklist

- [ ] **Size KV Cache slots by `B_active = QPS × E2EL`**, never by raw `QPS` alone;
- [ ] **Apply the `3×–4×` Output Token multiplier** when converting workload `TPM` into cloud `PTU` reservations;
- [ ] **Alert and auto-scale on `P99 ITL` and `Goodput`** rather than request-average `TPOT`.
