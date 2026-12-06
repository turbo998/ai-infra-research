# Enterprise Continuous Data Flywheel: Production Hard-Case Mining, Execution-Verified Synthetic Distillation (`671B → 14B`) & TCO Sizer (#818)

> **Executive Summary (3-Minute Read)**: Routing **`100%` of enterprise vertical production traffic (claims adjudication, compliance review, ticket triage, domain SQL/code)** permanently to a frontier **`671B/405B` model** requires **`112× H200` GPUs (`$8.92M` 3-year TCO, `14.8ms` ITL)** and plateaus at **`93.2%` accuracy** due to static prompt limits. Conversely, dumping raw unfiltered logs into SFT triggers severe **model collapse (`-11.4 pts` accuracy drop to `81.8%`) and memorizes customer PII**. By deploying a **4-Stage Closed-Loop Enterprise Data Flywheel**—(1) **`3.5%` High-Value Hard-Case Mining + Presidio PII Scrubbing** (capturing user UI edits, tool retries, and low-confidence margin queries with `0.0%` PII leakage), (2) **`$0` Nighttime Tidal `DeepSeek-R1` `Best-of-8` Execution-Verified Rejection Sampling** (cutting verified sample curation cost from `$18.50` human labeling to **`$0.012`/sample**, `-99.93%`), (3) **Weekly `SFT + DPO/SimPO` Distillation (`70%` new hard cases + `30%` Replay Buffer) into a `14B FP8` Specialist**, and (4) **Confidence Cascade Routing (`84.0%` traffic served on `14B FP8`, `16.0%` long-tail on `671B` Teacher)**—enterprises boost end-to-end domain accuracy to **`94.6%` (`+1.4 pts` above raw `671B`)**, cut primary decode ITL from `14.8ms` to **`3.8ms` (`3.89×` faster)**, and shrink the fleet from `112× H200` to **`28× H200` (`10× 14B + 18× 671B`, `-75.0%`)**, saving **`$6.12M` over 3 years**.

![Enterprise Continuous Data Flywheel & 671B-to-14B Synthetic Distillation Architecture](../../assets/svg/enterprise-data-flywheel-synthetic-distillation-domain-slm-tco-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (Architect's Quick-Glance Matrix)

| Dimension | ⛔ 100% Frontier `671B` Serving (Baseline) | ⚠️ Unfiltered Raw Log SFT (`14B`) | ✅ Closed-Loop Flywheel: 3.5% Mining + Verified R1 Distillation + 84/16 Cascade (Target) | Architectural Gain & Operating Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **Traffic Split** | `100%` on `671B FP8` | `100%` on uncalibrated `14B` | **`84.0%` on distilled `14B FP8` + `16.0%` long-tail on `671B`** | Combines SLM speed with frontier fallback |
| **Domain Task Accuracy** | `93.2%` (static prompt ceiling) | `81.8%` (`-11.4 pts` hallucination collapse) | **`94.6%` (`+1.4 pts` higher than raw `671B`)** | Internalizes domain edge cases into weights |
| **Decode Latency (ITL)** | `14.8 ms/tok` | `3.8 ms/tok` | **`3.8 ms/tok` on 84% primary path (`5.56 ms` weighted)** | **`3.89×` faster token streaming** |
| **Curation Cost / Sample** | `$18.50` human expert (`9-week` lag) | `$0.002` (noisy/unverified) | **`$0.012 / verified sample` on nighttime idle GPUs (`-99.93%`)** | Weekly `4.2-hour` automated model refresh |
| **PII Leakage & Forgetting** | High prompt token cost | ⛔ Memorizes PII + forgets base skills | **✅ `0.0%` PII (`Presidio` scrub) + `30%` Golden Replay Buffer** | Zero privacy leak; zero regression on base evals |
| **Fleet Size & 3-Yr TCO** | **`112× H200`** (**`$8.92M`** 3-Yr TCO) | `14× H200` (unusable in production) | **`28× H200` (`10× 14B + 18× 671B`, `$2.80M` 3-Yr TCO)** | **`-$6.12M` net savings (`-75.0%` GPUs)** |

---

## 2. Deep-Dive Q&A for Cloud & AI Solution Architects

### Q1: Why does fine-tuning on 100% of raw production logs cause model collapse, and why should we mine only the `3.5%` boundary hard cases?
* `96.5%` of raw production traffic consists of repetitive trivial queries that overfit surface phrasing, while unverified model outputs inject `5%–8%` subtle hallucinations back into the student's weights.
* By filtering exclusively for **4 high-leverage signals (`3.5%` of traffic)**—user UI edits (natural DPO pairs), tool/schema execution retries, router margin uncertainty (`[0.45, 0.70]`), and explicit thumbs-down—and running **MinHash deduplication + Presidio PII scrubbing**, every training gradient targets a genuine capability gap with **`0.0%` PII memorization**.

### Q2: How does Nighttime Tidal `Best-of-8` Execution-Verified Rejection Sampling replace `$18.50` human annotation at `$0.012/sample`?
* During `00:00–06:00` off-peak hours, idle online inference GPUs run `DeepSeek-R1 671B` to sample $N=8$ candidate trajectories per mined hard case, keeping only outputs that pass **deterministic code/SQL/rule verifiers + PRM scoring** to form clean $(x, y_{\text{win}}, y_{\text{lose}})$ SFT+DPO triples at **$0 incremental GPU CapEx**.

---

## 3. Mathematical Capacity Model & Architecture Comparison

$$\text{GPU}_{\text{Total}} = \left\lceil \frac{0.84 \times 500}{42.0} \right\rceil_{14\text{B}} + \left\lceil \frac{0.16 \times 500}{4.46} \right\rceil_{671\text{B}} = 10 + 18 = \mathbf{28\times\text{H200}} \quad (\text{vs. } 112\times\text{H200, }-75.0\%)$$

| Architecture Option | Domain Accuracy | Primary Decode ITL | Cost / Verified Sample | Refresh Cycle | Total GPU Fleet | 3-Year TCO |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A. 100% Frontier `671B` Serving** | `93.2%` | `14.8 ms` | N/A | Manual prompt patches | `112× H200` | `$8.92M` |
| **B. Human Expert Labeling + Quarterly SFT** | `93.8%` | `3.8 ms` | `$18.50` | `9 weeks` | `36× H200` | `$6.38M` (incl. `$3.7M` labels) |
| **C. Unfiltered Raw Log SFT** | `81.8%` (collapse) | `3.8 ms` | `$0.002` | Continuous degradation | `14× H200` | Unusable (fails SLA) |
| **D. Closed-Loop Flywheel `671B → 14B` (Target)** | **`94.6%` (`+1.4 pts`)** | **`3.8 ms` (`3.89×` faster)** | **`$0.012` (`-99.93%`)** | **Weekly (`4.2h`)** | **`28× H200` (`-75.0%`)** | **`$2.80M` (`-$6.12M`)** |

---

## 4. Production Go-Live Checklist & Companion Tools

- [ ] **Never Train on Unverified Model Outputs**: Gate all synthetic teacher traces through deterministic compilers, SQL explainers, or domain rule engines.
- [ ] **Blend `70%` New Hard Cases with `30%` Golden Replay Buffer** on every weekly distillation run and validate via a `5%` shadow canary before shifting `84%` traffic.
- 📱 **Interactive H5 Learning Lab**: [`docs/h5/data-flywheel-synthetic-distillation-slm-lab.html`](../h5/data-flywheel-synthetic-distillation-slm-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-data-flywheel-synthetic-distillation-domain-slm-tco-sizer.html`](../reports/enterprise-data-flywheel-synthetic-distillation-domain-slm-tco-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-data-flywheel-synthetic-distillation-domain-slm-tco-sizer-cards.html`](../reports/enterprise-data-flywheel-synthetic-distillation-domain-slm-tco-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_data_flywheel_synthetic_distillation_domain_slm_tco_sizer/run.py`](../../experiments/enterprise_data_flywheel_synthetic_distillation_domain_slm_tco_sizer/run.py)
