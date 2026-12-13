# Enterprise LLM Deployment Mode Selection & Full-Loaded TCO Crossover Guide: `Serverless PAYGO` vs. `Provisioned PTU` vs. `Self-Hosted K8s/AKS + vLLM/SGLang` (`#936`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-paygo-ptu-k8s-tco-crossover-spillover-936-faq.md`)](enterprise-paygo-ptu-k8s-tco-crossover-spillover-936-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#551`)**: **[Open PAYGO vs. PTU vs. Self-Hosted K8s Dual-Crossover & P80/P20 Spillover H5 Lab](../h5/paygo-ptu-k8s-tco-crossover-spillover-936-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-paygo-ptu-k8s-tco-crossover-spillover-936-sizer.html](../reports/enterprise-paygo-ptu-k8s-tco-crossover-spillover-936-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-paygo-ptu-k8s-tco-crossover-spillover-936-cards.html](../reports/enterprise-paygo-ptu-k8s-tco-crossover-spillover-936-cards.html)**
> 🔗 **Related H5 Academy**: [02 TPM/TPS & PTU Capacity](../h5-academy/02-tpm-tps-capacity.html?lang=en) · [TCO Crossover Foundation (`#916`)](enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-faq.en.md)

![Enterprise PAYGO vs PTU vs Self-Hosted K8s TCO Crossover Summary](../../assets/svg/enterprise-paygo-ptu-k8s-tco-crossover-spillover-936-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **The Two Full-Loaded TCO Crossovers (`u = 26%` & `u = 58%`, Including `$0.96M` 3-Year SRE Labor)**:
   - **`u < 26%` (or `< 1.2B Tokens/Mo`) $\rightarrow$ `Serverless PAYGO`**: Zero fixed CapEx/commitment for spiky or early-stage workloads;
   - **`26% ≤ u ≤ 58%` (or No Dedicated K8s GPU SRE Team) $\rightarrow$ `Provisioned PTU + PAYGO Spillover`**: Beats pure PAYGO by `38%–52%` once combined with the `0.2×` cached-input discount while avoiding `$0.96M` in 24×7 SRE staffing;
   - **`u > 58%` AND `> 4.6B Tokens/Mo` (`≥ 16–24× H200`) $\rightarrow$ `Self-Hosted K8s/AKS + vLLM/SGLang + Cloud Burst`**: Amortizes SRE labor and drops unit cost to **`$0.034 / 1M Tokens`**.
2. **The Diurnal Spike-Area Law (`62.5%` Peak Height = Only `6.8%` Token Volume)**:
   - For a `600 QPS` diurnal peak (`4.2×` peak-to-average, `18.6B Tokens/Mo`), sizing `24× H200` (`$1.73M`) for the `225 QPS` `P80` baseload captures **`93.2%` of total monthly tokens**, while spilling the top **`6.8%` spike volume** to cloud `PAYGO` costs just **`$0.25M` over 3 years** — cutting total 3-year TCO from `$6.48M` (PAYGO) / `$5.57M` (64-GPU peak K8s) to **`$2.28M` (saving `$3.29M–$4.20M / -59.1% to -64.8%`)** at **`91.4%` 24h utilization**.

| Metric (`600 QPS` Peak · `18.6B Tokens/Mo`) | ☁️ 100% Cloud `Serverless PAYGO` | 🎫 100% Peak-Sized `64× H200` K8s | ✅ Hybrid `24× H200 P80` + `6.8% PAYGO` + Tidal Backfill | Architect Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **Dedicated GPU Fleet** | `0` GPUs | `64× H200` (`100%` peak-sized) | **`24× H200` (`93.2%` volume) + `6.8%` PAYGO Burst** | **`-62.5%` dedicated GPUs** |
| **24-Hour Fleet Utilization** | N/A | `23.8%` (`76.2%` idle off-peak) | **`91.4%` (with nighttime batch/distillation backfill)** | **`3.84×` higher utilization** |
| **Full-Loaded Cost per 1M Tokens** | `$0.323 / 1M` | `$0.277 / 1M` (incl. `$0.96M` SRE) | **`$0.034 / 1M`** | **`9.5×` lower unit cost** |
| **3-Year Full-Loaded TCO** | **`$6.48M`** | **`$5.57M`** | **`$2.28M`** (`$1.73M` GPU + `$0.25M` Burst + `$0.30M` Ops) | **Saves `$3.29M–$4.20M`** |

---

## ✅ 2. Pre-Production Checklist

- [ ] Include `$0.96M / 3yr` (`3` FTE SREs) in every self-hosted K8s TCO model before comparing against cloud `PTU`;
- [ ] Size fixed `PTU` or `K8s` capacity at **`P80` (`~37.5%` of peak QPS)** to capture `93%+` of token area and spill the top `6.8%` needle to `PAYGO`;
- [ ] Backfill `22:00–07:00` idle GPU hours with preemptible `Kueue` batch, distillation, and `LLM-as-a-Judge` jobs.
