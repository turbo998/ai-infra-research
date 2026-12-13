# Enterprise GPU Capacity Sizer ("Three-Watermark" Bible), Exact `TPM / TPS / Cloud PTU` Conversion & `Little's Law` Concurrency Guide (`#934`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-gpu-ptu-tpm-tps-littles-law-three-watermarks-934-faq.md`)](enterprise-gpu-ptu-tpm-tps-littles-law-three-watermarks-934-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#549`)**: **[Open 3-Watermark GPU Sizer, TPM/TPS/PTU Converter & Little's Law Concurrency H5 Lab](../h5/gpu-ptu-tpm-tps-littles-law-three-watermarks-934-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-gpu-ptu-tpm-tps-littles-law-three-watermarks-934-sizer.html](../reports/enterprise-gpu-ptu-tpm-tps-littles-law-three-watermarks-934-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-gpu-ptu-tpm-tps-littles-law-three-watermarks-934-cards.html](../reports/enterprise-gpu-ptu-tpm-tps-littles-law-three-watermarks-934-cards.html)**
> 🔗 **Related H5 Academy**: [02 TPM/TPS Capacity](../h5-academy/02-tpm-tps-capacity.html?lang=en) · [03 Three GPU Watermarks](../h5-academy/03-gpu-sizing.html?lang=en) · [3-Watermark Sizer (`#914`)](enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq.en.md)

![Enterprise 3-Watermark GPU Sizer, TPM/TPS/PTU & Little's Law Summary](../../assets/svg/enterprise-gpu-ptu-tpm-tps-littles-law-three-watermarks-934-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **The Three-Watermark Sizing Law ($N_{\text{GPU}} = \max(N_{\text{VRAM}}, N_{\text{BW}}, N_{\text{Compute}})$)**:
   - **Watermark ① (`VRAM Capacity`)**: $M_{\text{total}} = R \cdot M_{\text{weights}} + B_{\text{active}} \cdot (I + O/2) \cdot \text{KV}_{\text{bytes/tok}}$ divided by `0.85 × HBM_per_GPU` (`28× H200`);
   - **Watermark ② (`HBM Bandwidth`)**: $\text{TP}_{\min} = \lceil P_{\text{active}} / (\text{BW}_{\text{eff}} \times \text{TPOT}_{\text{SLA}}) \rceil$ (`TP=4` on `70B FP8` to hit `11.7 ms` TPOT / `85.5 tok/s`);
   - **Watermark ③ (`Compute & Throughput`)**: Net Prefill + Decode TPS divided by per-GPU compliant throughput at the $\rho = 82\%$ Pareto knee (`32× H200`). Taking $\max(28, 4, 32)$ yields **`32× H200` (`$2.30M`, saving `$4.03M / -63.6%` vs. `88× H200` unoptimized sizing)**.
2. **`Little's Law` In-Flight Concurrency ($B_{\text{active}} = \text{QPS} \times \text{E2EL}$)**:
   - At `350 QPS`, `TTFT = 0.32s`, `O = 512`, and `TPOT = 11.7ms`, $\text{E2EL} = 6.30\text{ s}$, meaning **`2,205` concurrent sequences** occupy HBM simultaneously (`6.3×` higher than naive QPS-only estimates).
3. **Exact `QPS ➔ TPS ➔ Weighted TPM ➔ Cloud PTU` Conversion (`-56.5%` PTUs)**:
   - Accounting for the `4.0×` output token weight and `0.2×` cached input discount under an **`80%` prefix cache hit rate** shrinks weighted throughput from `215.0M` to **`104.9M TPM`**, cutting cloud reservations from `672` to **`292 PTUs (-56.5%)`**.

| Metric (`350 QPS @ 8K in / 512 out`) | ⛔ Naive Weight-Only (`8× H200`) | ⚠️ Unoptimized No-Cache (`88× H200`) | ✅ 3-Watermark + `80% Prefix Cache` (`32× H200`) | Architect Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **`Little's Law` Active Sequences ($B_{\text{active}}$)** | Ignored (`350` assumed) | `3,850` slots (`11.0s` E2EL) | **`2,205` slots (`6.30s` E2EL)** | **`-42.7%` in-flight KV footprint** |
| **3 Watermarks $(N_{\text{VRAM}}, N_{\text{BW}}, N_{\text{Comp}})$** | `(8, 4, 8)` ➔ OOM crash | `(72, 8, 88) ➔ 88× H200` | **`max(28, 4, 32) = 32× H200`** | **Zero OOM & zero over-buying** |
| **Cloud Provisioned Quota (`Azure PTU`)** | Severe HTTP 429s | `672 PTUs` | **`292 PTUs` (`0.2×` cached input discount)** | **Saves `-56.5%` cloud PTUs** |
| **3-Year Self-Hosted Fleet & TCO** | `$0.58M` (Unusable) | `88× H200` (`$6.34M`) | **`32× H200` (`$2.30M`)** | **Saves `$4.03M (-63.6%)`** |

---

## ✅ 2. Pre-Production Checklist

- [ ] Always compute all three watermarks $(N_{\text{VRAM}}, N_{\text{BW}}, N_{\text{Compute}})$ and size to their maximum;
- [ ] Multiply arrival `QPS` by full `E2EL` (`TTFT + O × TPOT`) via Little's Law before sizing KV Cache VRAM;
- [ ] Apply the `0.2×` cached-input and `4.0×` output token weights when converting raw `TPM` into cloud `PTU / MU` reservations.
