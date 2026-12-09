# Enterprise Teacher-Student `SLM` Distillation Flywheel & `82/18` Logprob-Entropy Cascade Router Architecture & ROI Sizer Guide (`2.66-Day` Payback · `#907`)

> 🌐 **Language**: **[简体中文 (`enterprise-teacher-student-distillation-cascade-router-907-faq.md`)](enterprise-teacher-student-distillation-cascade-router-907-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#522`)**: **[Open Teacher-Student Distillation Flywheel, 2.66-Day Payback & 82/18 Cascade Router H5 Lab](../h5/teacher-student-distillation-cascade-907-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-teacher-student-distillation-cascade-router-907-sizer.html](../reports/enterprise-teacher-student-distillation-cascade-router-907-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-teacher-student-distillation-cascade-router-907-cards.html](../reports/enterprise-teacher-student-distillation-cascade-router-907-cards.html)**
> 🔗 **Related Deep Dives**: [Parallelism & Quantization (`#891`)](enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-faq.en.md) · [3-Watermark GPU Sizer (`#893`)](enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-faq.en.md) · [Platform TCO & Tidal Backfill (`#894`)](enterprise-ai-platform-paygo-ptu-k8s-gateway-breakthrough-radar-894-faq.en.md)

![Enterprise Teacher-Student SLM Distillation & 82/18 Cascade Router Summary](../../assets/svg/enterprise-teacher-student-distillation-cascade-router-907-faq-summary.svg)

---

## 📌 1. Executive Summary

1. **Execution-Verified Nighttime Distillation (`671B Teacher → 14B-FP8 Student`) Pays Back in `2.66 Days`**:
   - Harvesting `80,000` verifier-filtered `Best-of-8` trajectories on `$0` nighttime idle `671B` GPUs (`$11,420` equivalent compute vs. `$1.48M` human labeling) lifts `14B-FP8` domain accuracy from `79.2%` to **`93.4%`**.
2. **`82/18` First-3-Token Logprob-Entropy Cascade Router Beats Raw `671B` Accuracy (`94.7%` vs. `93.8%`)**:
   - **`82%` of traffic** with low first-3-token entropy ($H < 0.35$) completes on **`8× H200` (`14B-FP8`, `TP=1`, `5.8 ms` ITL)**; **`18%` uncertain queries** escalate within `18 ms` to **`16× H200` (`671B Teacher`)**.
3. **Production TCO Impact (`450 QPS`)**: Shrinks the fleet from `96× H200` (`$6.91M`) to **`24× H200` (`$1.73M`, saving `72× H200` / `-$5.18M / -75.0%` over 3 years)**.

| Core Metric (`450 QPS` Enterprise Production Platform) | ⛔ Option A: 100% `671B Teacher` (`96× H200`) | ⚠️ Option B: Un-Distilled `14B` (`79.2%` Acc) | ✅ Option C: `Distilled 14B (8×H200, 82%) + Logprob-Entropy Cascade to 671B (16×H200, 18%)` | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Domain Task Accuracy** | `93.8%` | `79.2%` | **`94.7%` (`+0.9 pts` over raw Teacher)** | **Higher accuracy at 1/4th GPUs** |
| **Weighted `P95 TTFT` & Primary `ITL`** | `360 ms` / `13.4 ms` | `145 ms` / `5.8 ms` | **`182 ms` (`1.98×` faster) / `5.8 ms` (`TP=1`)** | **Sub-6ms primary streaming** |
| **Distillation Cost & Payback** | — | — | **`$11,420` (`$4,290/day` saved $\Rightarrow$ `2.66-day` payback)** | **Pays back in `<3 days`** |
| **Fleet Size & 3-Year Total TCO** | `96× H200` (**`$6.91M`**) | `16× H200` (unusable) | **`24× H200` (`8 Student + 16 Teacher`, `$1.73M`)** | **Saves `72× H200` (`-$5.18M`)** |

---

## ✅ 2. Pre-Production Checklist

- [ ] **Filter synthetic Teacher trajectories with deterministic verifiers (`Best-of-8`)** before student SFT/DPO;
- [ ] **Gate cascade escalation on first-3-token logprob entropy ($H \ge 0.35$)** and route escalated queries into the nightly hard-case mining queue;
- [ ] **Run `14B-FP8` student replicas at `TP=1`** for zero inter-GPU communication overhead.
