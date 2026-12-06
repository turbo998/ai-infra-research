# Enterprise Test-Time Compute (`TTC / Long-CoT`) & 3-Tier Difficulty Cascade Router (`+ PRM Early-Stop`) Sizer Guide (#806)

> **Language / 语言**: [简体中文](./enterprise-test-time-compute-long-cot-prm-cascade-router-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/test-time-compute-long-cot-prm-cascade-router-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-test-time-compute-long-cot-prm-cascade-router-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-test-time-compute-long-cot-prm-cascade-router-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_test_time_compute_long_cot_prm_cascade_router_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise Test-Time Compute & 3-Tier Difficulty Cascade Router + PRM Early-Stop Sizer Summary](../../assets/svg/enterprise-test-time-compute-long-cot-prm-cascade-router-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | Option A: Unconstrained `671B` Reasoning on 100% of Traffic (`Overthinking Trap` · `4,800` Mean CoT Tokens) | Option B: Binary Fast/Slow Router (`55%` `70B` + `45%` Unconstrained `671B R1`) | Option C: Single-Model Thinking Toggle (No PRM Early-Stop) | Option D: **`8ms` 3-Tier Difficulty Router (`55% / 30% / 15%`) + Tiered `<think>` Budgets + `PRM` Confidence Early-Stop** ✅ |
|---|---|---|---|---|
| **Target Enterprise Workload (`500 QPS`)** | Mixed enterprise gateway: **`55%` factual/RAG lookup**, **`30%` moderate SQL/coding**, **`15%` hard math/architecture/debugging** | Same (routes `55%` simple queries to fast mode, but leaves `45%` unconstrained) | Same (toggles `<think>`, but suffers circular self-doubt loops on hard prompts) | Same (`8ms` `DeBERTa-v3` classifier on `MIG` sets `<think>` budget to `0 / 1,024 / 4,096` tokens + step-level `PRM` halts thinking once `PRM_score ≥ 0.96` for 3 steps) |
| **Mean Output Tokens/Req (`CoT + Answer`)** | **`5,400 Tokens / req`** (`4,800` CoT + `600` answer · **`9.0×` token inflation!**) | **`2,760 Tokens / req`** | **`1,850 Tokens / req`** | **`1,080 Tokens / req` ✅ (`480` mean CoT + `600` answer · `-80.0%` total output tokens!)** |
| **Cluster Decode Generation Rate (`Out TPS`)** | **`2,700,000 tok/s` ❌** (`17,100` concurrent in-flight requests) | `1,380,000 tok/s` | `925,000 tok/s` | **`540,000 tok/s` ✅ (`-80.0%` decode & KV footprint)** |
| **Weighted Mean End-to-End Latency (`E2EL`)** | **`34.2 seconds` ❌** | `16.8 seconds` | `11.4 seconds` | **`5.8 seconds` ✅ (`1.8s` on Tier 1 queries · `5.90×` faster overall)** |
| **Hard Benchmark Accuracy (`AIME / LiveCodeBench`)** | `92.4%` | `92.1%` | `91.8%` | **`92.8%` ✅ (eliminating circular overthinking prevents self-contradiction)** |
| **Total Fleet & 3-Year TCO (`500 QPS`)** | **`192× H200` (`$15.12M` ❌)** | **`104× H200` (`$8.19M`)** | **`72× H200` (`$5.67M`)** | **`40× H200` (`$3.15M` · Saves `152× H200` = `$11.97M / -79.2%` over 3 years!)** |

---

## 2. Core Architectural Deep Dive: Curing the `9.0×` Overthinking Trap via `55/30/15` Difficulty Routing & `PRM` Early-Stopping

### Q1: Why does enabling unconstrained `<think>` across an enterprise gateway inflate GPU demand by `4.8×` (`192` vs. `40` GPUs)?
When `55%` of factual RAG lookups and `30%` of routine SQL/code queries are allowed to emit `4,800` `<think>` tokens unnecessarily, total output tokens jump from `600` to `5,400` (`9.0×`), expanding Little's Law residency time to **`34.2s`** and in-flight concurrency to **`17,100` requests**.

### Q2: How do 3-Tier Thinking Budgets and Step-Level `PRM` Early-Stopping cut output tokens by `-80.0%` (`5,400 ➔ 1,080`) with `+0.4 pts` higher accuracy?
1. **Tier 1 (`55%` Factual/Lookup, $s < 0.35$)**: Pre-fills `</think>` immediately (`0` thinking tokens, `600` answer tokens, `1.8s` E2EL).
2. **Tier 2 (`30%` Moderate SQL/Code, $0.35 \le s < 0.78$)**: Caps thinking at `1,024` tokens (`760` mean CoT tokens), smoothly injecting `</think>` via `XGrammar` (`#803`) so the final answer is never truncated.
3. **Tier 3 (`15%` Hard Reasoning, $s \ge 0.78$)**: Monitors paragraph boundaries (`\n\n`) with a lightweight **Process Reward Model (`PRM`)**; when `3` consecutive steps reach confidence $\ge 0.96$ (or loop detection fires), `</think>` is injected immediately — trimming hard CoT length by **`-36.5%` (`4,800 ➔ 3,048` tokens)** and cutting fleet size from `192× H200` to **`40× H200` (`-$11.97M`)**.

---

## 3. Quantitative Decision Matrix (`500 QPS` Enterprise Reasoning Gateway)

| Metric | Option A: Unconstrained `671B` | Option B: Binary `55/45` Router | Option C: Thinking Toggle Only | Option D: **3-Tier Router + Budget + `PRM` Early-Stop** ✅ |
|---|---|---|---|---|
| **Mean Thinking / Total Output Tokens** | `4,800` / `5,400` ❌ | `2,160` / `2,760` | `1,250` / `1,850` | **`480` / `1,080` ✅ (`-80.0%` total output)** |
| **Cluster Decode Throughput (`tok/s`)** | `2,700,000` ❌ | `1,380,000` | `925,000` | **`540,000` ✅** |
| **Weighted Mean `E2EL` (Seconds)** | `34.2 s` ❌ | `16.8 s` | `11.4 s` | **`5.8 s` ✅ (`5.90×` faster)** |
| **Hard Benchmark Accuracy (`AIME/Code`)** | `92.4%` | `92.1%` | `91.8%` | **`92.8%` ✅** |
| **Total Fleet & 3-Year TCO** | `192× H200` (`$15.12M`) | `104× H200` (`$8.19M`) | `72× H200` (`$5.67M`) | **`40× H200` (`$3.15M` · Saves `$11.97M / -79.2%`)** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Gate Reasoning Models with an `8ms` Difficulty Classifier on `Hardware MIG`**: Pre-fill `</think>` for the `55%` of factual/summary queries that gain zero benefit from test-time compute.
- [ ] **2. Enforce Grammar-Guided `</think>` Budget Closing (`XGrammar`)**: Never let `max_tokens` truncate a response inside the `<think>` block before the final answer is emitted.
- [ ] **3. Enable Step-Level `PRM` Confidence Early-Stopping**: Terminate circular *"Wait, let me double-check..."* reflection loops once step confidence exceeds `0.96`.
