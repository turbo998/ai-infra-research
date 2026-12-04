# Enterprise Multi-Tenant `MaaS` Platform Architecture & FinOps Chargeback Guide: `40 Siloed Department GPU Pools` vs. `Shared S-LoRA Base + Hardware MIG + WCU Fair Queueing + Tidal Backfill` Sizer (`#754`)

> **Language / 语言**: [简体中文](./enterprise-multitenant-maas-slora-mig-wcu-tidal-finops-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/multitenant-maas-slora-mig-wcu-tidal-finops-lab.html) · [🧮 Interactive HTML Sizer](../reports/enterprise-multitenant-maas-slora-mig-wcu-tidal-finops-sizer.html) · [🃏 7-Card 4:5 Visual Report](../reports/enterprise-multitenant-maas-slora-mig-wcu-tidal-finops-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_multitenant_maas_slora_mig_wcu_tidal_finops_sizer/run.py)

![Enterprise Multi-Tenant MaaS S-LoRA, MIG, WCU Fair Queue & Tidal FinOps Sizer Summary](../../assets/svg/enterprise-multitenant-maas-slora-mig-wcu-tidal-finops-sizer-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Department-Siloed GPU Clusters (`40 Departments × 4 H200 = 160× H200`, `$10.44M`) Waste `77.2%` of Compute**:
   - Loading 40 separate copies of a `70B FP8` base model wastes `2,880 GB` of HBM and leaves average 24h utilization at just `22.8%`. Yet naive FIFO sharing without tenant quotas lets a single bursty batch job spike P0 interactive `P99 TTFT` to `4,820 ms` (`49.2%` Goodput).
2. **`S-LoRA` Shared Base (`36× H200`) + Hardware `MIG` Compliance Zone (`4× H200`) + `WCU (1 : 0.15 : 4.0)` `dVTC` Fair Queueing + Nighttime Tidal Backfill**:
   - Consolidates `160× H200` down to **`40× H200` (`-75.0%` GPUs, `88.6%` 24h utilization)**, protects P0 interactive SLOs at **`235 ms` `P99 TTFT` (`99.7%` Goodput)**, incentivizes `91.5%` Prefix Cache hit rates via `0.15×` cached-input `WCU` billing, and saves **`$7.83M` over 3 years** (`$21,748 / department / year`).

---

## 📊 2. 4-Way Multi-Tenant MaaS Architecture Matrix (`40` Business Units · `350 QPS` Aggregate Peak)

| Metric | 1. 40 Siloed Cloud `PTU` Subscriptions<br>(`960 PTUs` Total) | 2. 40 Siloed Self-Hosted Pools<br>(`160× H200` · 4 GPUs/Dept) | 3. Unprotected Shared Pool<br>(`48× H200` · FIFO Noisy Neighbor) | 4. `#754` `36×H200 S-LoRA` +<br>**`4×H200 MIG` + `WCU` Fair Queue** |
| :--- | :---: | :---: | :---: | :---: |
| **Provisioned Fleet** | `960 PTUs` | `160× H200` | `48× H200` | **`40× H200` (`-75.0%` vs Silos)** |
| **24-Hour Average Utilization** | `26.5%` | `22.8%` ❌ | `64.5%` | **`88.6%` ✅ (Tidal Backfill)** |
| **P0 Interactive `P99 TTFT`** | `340.0 ms` | `250.0 ms` ✅ | **`4,820.0 ms` ❌** | **`235.0 ms` ✅ (`0` Starvation)** |
| **P0 Dual-SLO `Goodput %`** | `95.0%` | `98.8%` | **`49.2%` ❌** | **`99.7%` ✅ (`+50.5 pts`)** |
| **Platform `Prefix Cache` Hit** | `62.0%` | `68.0%` | `45.0%` | **`91.5%` (`0.15× WCU` Incentive)** |
| **3-Year All-In TCO (`USD`)** | `$8,985,600` | `$10,439,040` | `$3,131,712` | **`$2,609,760` (Saves `$7.83M`)** |
| **Annual Cost per Department** | `$74,880 / yr` | `$86,992 / yr` | `$26,098 / yr` | **`$21,748 / dept / yr` (`4.0×` lower)** |

---

## ✅ 3. Pre-Production Architect Checklist

- [ ] **Standardize Internal Chargeback on `WCU = 1.0×Uncached_In + 0.15×Cached_In + 4.0×Out`** with `CIR/PIR` burstable token buckets and `P0/P1/P2` priority lanes.
