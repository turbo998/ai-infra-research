# Enterprise Cloud Provisioned Throughput (`Azure OpenAI / Bailian PTU`) vs. Serverless `PAYGO` vs. Self-Hosted `K8s/AKS` Hybrid `P80/P20` Spillover FinOps Sizer (#848)

> **Executive Summary (3-Minute Read)**: Enterprise AI workloads follow a sharp **diurnal bimodal curve (`600 QPS` weekday peaks at `10:00` and `14:30` vs. `133.3 QPS` 24-hour average = `4.5×` peak-to-average ratio)**. Provisioning **`100%` of peak capacity (`64× H200` self-hosted = `$4.61M` or `500` Cloud PTUs)** leaves **`62.0%` of reserved hardware idle** across off-peak and overnight hours (`38.0%` average utilization), whereas running `100%` on retail Serverless PAYGO costs **`$5.84M`** over 3 years—and sizing only for average load without spillover triggers **`38.5%` HTTP 429 rate-limit failures** during business hours. Because **the top `62.5%` of peak QPS height (`225 → 600 QPS`) represents only `6.8%` of total monthly token volume (area under the curve)**, architecting a **Hybrid `P80` Base (`24× H200` AKS or `200` PTUs serving `93.2%` of tokens at `$1.73M`) + `P20` Proactive Gateway Spillover to Serverless PAYGO (`6.8%` of tokens at `$0.25M`) + Nighttime Tidal Backfill** eliminates **`0.0%` HTTP 429 errors**, lifts base cluster utilization to **`91.4%`**, shrinks dedicated GPUs by **`-62.5%` (`64 → 24× H200`)**, and cuts 3-year total TCO to **`$1.98M` (saving `$2.63M / -57.0%` vs. 100% Peak Reserved and `$3.86M / -66.1%` vs. Pure PAYGO)**.

![Enterprise Cloud PTU vs Serverless PAYGO vs Self-Hosted AKS Hybrid Spillover Sizer](../../assets/svg/enterprise-cloud-ptu-paygo-spillover-aks-hybrid-burst-finops-sizer-faq-summary.svg)

---

## 1. Executive Summary Card: 4-Strategy FinOps Comparison Matrix (`600 QPS` Peak)

| Procurement Strategy | Dedicated Fleet / PTUs | Peak HTTP 429 Rate | 24h Base Utilization | PAYGO Burst Token Share | 3-Year Total TCO |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **⛔ 100% Pure Serverless PAYGO** | `0` GPUs / `0` PTUs | `0.0%` | N/A | `100.0%` | **`$5.84M`** |
| **⚠️ Mean-Sized Only (No Spillover)** | `24× H200` (`200 PTUs`) | **`38.5%` (Retry storm!)** | `78.0%` | `0.0%` | `$1.73M` (Broken SLA) |
| **⚠️ 100% Peak Reserved (Baseline)** | **`64× H200` (`500 PTUs`)** | `0.0%` | `38.0%` (`62%` idle) | `0.0%` | **`$4.61M`** |
| **✅ `P80` Base + `P20` PAYGO Spillover** | **`24× H200` (`200 PTUs`)** | **`0.0%` (Proactive gate)** | **`91.4%` (+Night Tidal)** | **Only `6.8%` (`$0.25M`)** | **`$1.98M` (`-$2.63M` to `-$3.86M`)** |

---

## 2. Companion Interactive Tools & Reproducible Model

- 📱 **463rd Interactive H5 Learning Lab**: [`docs/h5/cloud-ptu-paygo-spillover-aks-hybrid-finops-lab.html`](../h5/cloud-ptu-paygo-spillover-aks-hybrid-finops-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-cloud-ptu-paygo-spillover-aks-hybrid-burst-finops-sizer.html`](../reports/enterprise-cloud-ptu-paygo-spillover-aks-hybrid-burst-finops-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-cloud-ptu-paygo-spillover-aks-hybrid-burst-finops-sizer-cards.html`](../reports/enterprise-cloud-ptu-paygo-spillover-aks-hybrid-burst-finops-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_cloud_ptu_paygo_spillover_aks_hybrid_burst_finops_sizer/run.py`](../../experiments/enterprise_cloud_ptu_paygo_spillover_aks_hybrid_burst_finops_sizer/run.py)
