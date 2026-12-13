# Enterprise LLM Deployment Mode Selection & Full-Loaded TCO Crossover Guide: `Serverless PAYGO` vs. `Provisioned PTU (P80 Baseload + PAYGO Spillover)` vs. `Self-Hosted K8s/AKS + vLLM/SGLang` (`#916`)

> 🌐 **Language**: **[简体中文 (`enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-faq.md`)](enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#531`)**: **[Open PAYGO vs. PTU vs. Self-Hosted K8s TCO Crossover & P80/P20 Spillover H5 Lab](../h5/paygo-ptu-self-hosted-k8s-tco-916-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-sizer.html](../reports/enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-cards.html](../reports/enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-cards.html)**
> 🔗 **Related Deep Dives**: [TPM/TPS/PTU Conversion (`#915`)](enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-faq.en.md) · [Cloud PTU & Burst FinOps (`#848`)](enterprise-cloud-ptu-paygo-spillover-aks-hybrid-burst-finops-sizer-faq.en.md)

![Enterprise Serverless PAYGO vs PTU vs Self-Hosted K8s TCO Crossover Summary](../../assets/svg/enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **The Two Golden Utilization Crossovers (`26%` & `58% / 4.6B Tokens/Month`)**:
   - **Zone 1 (`< 26%` Average Utilization or `< 0.6B Tokens/Month`) → `100% Serverless PAYGO + Batch API`**: Zero fixed commitment and zero SRE staffing overhead.
   - **Zone 2 (`26%–58%` Utilization or `0.6B–4.6B Tokens/Month`) → `Provisioned PTU Baseload (with 75% Prefix Cache Discount) + Gateway Spillover to PAYGO`**: Avoids `$0.96M` in 3-year 24×7 AI Infra SRE staffing while beating pure PAYGO by `40%+`.
   - **Zone 3 (`> 58%` Utilization & `> 4.6B Tokens/Month`, or Private Fine-Tuned Weights) → `Self-Hosted K8s/AKS + vLLM/SGLang Baseload + Nighttime Tidal Backfill + PAYGO Peak Spillover`**.
2. **Geometric Peak-Shaving Law (`Top 62.5% Peak Height = Only 6.8% Token Volume`)**:
   - Under a `4.2×` diurnal peak-to-average curve (`600 QPS` peak), the top `62.5%` of QPS height (`225 → 600 QPS`) represents only **`6.8%` of total monthly tokens**.
   - Sizing **`24× H200` (or `200 PTUs`)** for the `93.2%` steady baseload, spilling the top `6.8%` needle spikes to `Serverless PAYGO` (`$0.25M/3yr`), and backfilling nighttime valleys with offline distillation/batch jobs (`91.4%` 24h utilization) cuts 3-year full-loaded TCO from `$6.48M` (PAYGO) / `$5.52M` (`64× H200` peak K8s) to **`$2.28M` (saving `$3.24M–$4.20M / -58.7%`)**.

| Deployment Architecture (`600 QPS` Peak · `18.6B Tok/Mo`) | 24h Effective Utilization | `HTTP 429` Error Rate | 3-Yr Compute + Power | 3-Yr SRE + Spillover | **Full-Loaded 3-Yr TCO** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Option A: `100% Serverless PAYGO`** | Cloud shared | `0.8%–2.5%` | `$6.48M` | `$0.00M` | **`$6.48M`** |
| **Option B: `100% Peak-Sized 64× H200 K8s`** | `23.8%` (`76.2%` idle) | `0.0%` | `$4.56M` | `$0.96M` (`3` SREs) | **`$5.52M`** |
| **Option C: `100% Peak-Sized 520 PTUs`** | `23.8%` | `0.0%` | `$4.68M` | `$0.15M` | **`$4.83M`** |
| **✅ Option D: `24× H200 Baseload + 6.8% PAYGO Spillover + Night Backfill`** | **`91.4%`** | **`0.0%`** | **`$1.73M`** | **`$0.30M` SRE + `$0.25M` Spill** | **`$2.28M` (`-$3.24M to -$4.20M`)** |

---

## ✅ 2. Pre-Production Checklist

- [ ] **Include `$0.96M / 3-yr` 24×7 AI Infra SRE staffing and `4.2×` diurnal peak-to-average ratios** in every buy-vs-build spreadsheet;
- [ ] **Never size dedicated GPUs or PTUs for the top `6%–10%` needle-spike token area**; configure AI Gateway spillover at `85%` baseload saturation;
- [ ] **Use K8s `Kueue` priority preemption** to backfill nighttime GPU valleys with distillation, evaluation, and batch document pipelines.
