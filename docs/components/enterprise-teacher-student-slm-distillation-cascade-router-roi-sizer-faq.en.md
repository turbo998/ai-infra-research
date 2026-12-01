# Enterprise Teacher-Student SLM Distillation Flywheel (`671B/70B Teacher → 8B/14B Student SLM`), `82/18` Confidence Cascade Router & `2.66-Day` GPU Payback ROI Sizer (`#699`)

> **Language / 语言**: [简体中文](./enterprise-teacher-student-slm-distillation-cascade-router-roi-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/teacher-student-slm-distillation-cascade-router-roi-sizer-lab.html) · [🧮 Interactive Capacity Sizer](../reports/enterprise-teacher-student-slm-distillation-cascade-router-roi-sizer.html) · [🃏 7-Card 4:5 Visual Report](../reports/enterprise-teacher-student-slm-distillation-cascade-router-roi-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_teacher_student_slm_distillation_cascade_router_roi_sizer/run.py)

---

## 📌 3-Minute Executive Summary for Cloud & AI Solution Architects

Across mature enterprise AI platforms (`400 QPS` peak), **`80%–85%` of production traffic consists of repetitive vertical tasks** (Text-to-SQL, JSON extraction, ticket routing, compliance tagging). Serving 100% of requests on a `70B/671B` flagship model requires **`96× H200` (`$2.09M/yr` = `$5,720/day`)**, while dropping in an un-distilled zero-shot `14B` SLM collapses accuracy by **`-14.6 pts` (`93.8% → 79.2%`)**.

This playbook establishes the quantitative **Online Log-Flywheel Distillation + `82/18` Confidence Cascade Architecture (`Scheme C`)**:

1. **`$11,420` One-Time Distillation CapEx Paid Back in `2.66 Days` (`63.9 Hours`)**:
   - Filtering `120,000` production prompts through the `70B/671B` Teacher + deterministic AST/schema/unit-test verifiers yields **`80,000` gold trajectories**; running `18 hours` of `SFT + DPO/GRPO` on `16× H200` (`$714` compute + `$10,706` synthesis = **`$11,420` total**) lifts `14B-FP8` Student accuracy from `79.2%` to **`93.4%`**.
   - Serving `82%` of traffic on **`8× H200` (`14B-FP8 TP=1`, `6.2 ms` `TPOT`)** and escalating the `18%` low-confidence tail (`min_token_logprob < -0.35`) to **`16× H200` (`70B/671B` Teacher)** cuts the fleet from `96` to **`24× H200` (`-75.0%` GPUs, saving `$4,290/day`)**, paying back the `$11,420` distillation run in **`2.66 days`** and lifting combined accuracy to **`94.6%` (`+0.8 pts` above 100% Teacher)** while saving **`$4,686,148` over 3 years**.

![Enterprise Teacher-Student SLM Distillation & 82/18 Cascade Summary](../../assets/svg/enterprise-teacher-student-slm-distillation-cascade-router-roi-sizer-faq-summary.svg)

---

## 📊 Three-Scheme Accuracy, Latency, Payback & 3-Year TCO Matrix (`400 QPS`)

| Dimension | Scheme A: `100%` Flagship `70B/671B` Teacher<br>(`96× H200`) | Scheme B: Zero-Shot `14B` Without Distillation<br>(`12× H200`) | Scheme C (`#699` Recommended): Distilled `14B` (`82%`) + Teacher Cascade (`18%`)<br>(`8 Student + 16 Teacher = 24× H200`) |
| :--- | :---: | :---: | :---: |
| **Total Fleet (`H200 141GB`)** | `96× H200` | `12× H200` | **`24× H200` (`-75.0%` vs. Scheme A)** |
| **Domain Task Accuracy** | `93.8%` ✅ | `79.2%` ❌ | **`94.6%` ✅ (`+0.8 pts` above 100% Teacher)** |
| **Weighted `P99 TTFT`** | `385.0 ms` | `125.0 ms` | **`172.0 ms` (`2.24×` faster than Scheme A)** |
| **Weighted `P99 TPOT`** | `15.4 ms` | `6.2 ms` | **`7.9 ms` (`1.95×` faster than Scheme A)** |
| **Distillation CapEx Payback** | N/A | N/A | **`2.66 Days` (`$11,420` / `$4,290/day` saved)** |
| **3-Year Total TCO (incl. refresh)** | `$6,263,424` | `$782,928` *(unusable)* | **`$1,577,276` (Saves `$4,686,148` over 3 years)** |
