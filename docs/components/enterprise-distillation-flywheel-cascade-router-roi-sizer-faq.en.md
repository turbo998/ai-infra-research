# Enterprise Teacher-Student Distillation Flywheel & `80/20` Entropy-Gated Cascade Router Selection & ROI Sizer Guide (`#763`)

> **Language / 语言**: [简体中文](./enterprise-distillation-flywheel-cascade-router-roi-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/distillation-flywheel-cascade-router-roi-lab.html) · [🧮 Interactive HTML Sizer](../reports/enterprise-distillation-flywheel-cascade-router-roi-sizer.html) · [🃏 7-Card 4:5 Visual Report](../reports/enterprise-distillation-flywheel-cascade-router-roi-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_distillation_flywheel_cascade_router_roi_sizer/run.py)

![Enterprise Teacher-Student Distillation Flywheel & 80/20 Cascade Router Sizer Summary](../../assets/svg/enterprise-distillation-flywheel-cascade-router-roi-sizer-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Breaking the Accuracy-vs.-Cost Trade-Off Across `500 QPS` Enterprise Traffic (`36B Tokens/Month`)**:
   - Routing `100%` of requests to a `671B/405B` frontier model achieves `94.8%` accuracy but requires **`88× H200` (`$5.74M` 3-year TCO)**, whereas an uncalibrated off-the-shelf `14B` model drops accuracy to **`79.2%`**.
2. **Nighttime Teacher-Student Distillation Flywheel (`3.1-Day Payback`) + `80/20` First-3-Token Entropy-Gated Cascade Router (`8× H200 Student` + `16× H200 Teacher` = `24× H200`)**:
   - Uses off-peak nighttime `671B` Teacher capacity to synthesize `50,000` verified domain traces and distill a **`14B-FP8` Student** (`94.1%` accuracy on routine tasks, `50 QPS/GPU`).
   - Routes `80%` of traffic to the **`8× H200` Student pool** (`165 ms` TTFT, `7.8 ms` TPOT) and escalates `20%` complex/uncertain queries (detected via pre-router + first-3-token logprob entropy in `<24 ms`) to the **`16× H200` `671B` Teacher pool**, achieving **`94.6%` overall accuracy**, cutting fleet size by **`-72.7%` (`88 → 24× H200`)**, and saving **`$4.18M` vs. 100% self-hosted frontier (`$5.99M` vs. Cloud APIs) over 3 years**!

---

## 📊 2. 4-Way Enterprise Model Routing & Distillation Matrix (`500 QPS` · `36B Tokens/Mo`)

| Metric | 1. 100% Cloud Frontier API<br>(`GPT-4o / Claude / R1 API`) | 2. 100% Self-Hosted `671B`<br>(`88× H200` Frontier Only) | 3. 100% Uncalibrated `14B`<br>(`12× H200` Off-the-Shelf) | 4. `#763` Distilled `80/20` Cascade<br>**(`8×H200 14B` + `16×H200 671B`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Provisioned `H200` Fleet** | Cloud PAYGO/PTU | `88× H200` | `12× H200` | **`24× H200` (`8` Student + `16` Teacher · `-72.7%`)** |
| **Weighted `P99 TTFT / TPOT`** | `480 ms / 18.5 ms` | `310 ms / 14.2 ms` | `155 ms / 7.5 ms` | **`195 ms / 9.4 ms` ✅** |
| **End-to-End Task Accuracy** | `94.8%` | `94.8%` | **`79.2%` ❌** | **`94.6%` ✅ (`99.8%` Parity)** |
| **3-Year All-In TCO (`USD`)** | `$7,560,000` | `$5,741,472` | `$782,928` | **`$1,565,856` (Saves `$4.18M–$5.99M`)** |
| **Blended `$/1M Goodput Tokens`** | `$0.194 / 1M` | `$0.148 / 1M` | `$0.025 / 1M` | **`$0.040 / 1M` (`3.70×` lower)** |

---

## ✅ 3. Pre-Production Architect Checklist

- [ ] **Run Automated Weekly Nighttime Distillation** on anonymized hard queries escalated to the `671B` Teacher pool (`3.1-day` compute payback).
- [ ] **Gate Student-to-Teacher Escalation on First-3-Token Logprob Entropy (`<24 ms`)** to avoid full-generation serial cascade delays.
