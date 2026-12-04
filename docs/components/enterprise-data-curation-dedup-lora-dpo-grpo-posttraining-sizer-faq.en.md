# Enterprise 50B-Token Data Curation, GPU Dedup & Post-Training (`Full SFT` vs. `LoRA + DPO` vs. `verl Disaggregated GRPO`) Architecture & Sizing Guide

> **Language / 语言**: [简体中文](./enterprise-data-curation-dedup-lora-dpo-grpo-posttraining-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/data-curation-dedup-lora-dpo-grpo-posttraining-lab.html) · [🧮 HTML Interactive Sizer](../reports/enterprise-data-curation-dedup-lora-dpo-grpo-posttraining-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-data-curation-dedup-lora-dpo-grpo-posttraining-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_data_curation_dedup_lora_dpo_grpo_posttraining_sizer/README.md)

![Enterprise Data Curation & Post-Training Summary](../../assets/svg/enterprise-data-curation-dedup-lora-dpo-grpo-posttraining-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Read)

| Dimension | Option A: Dedicated Training Silo (`128`-Node CPU Spark Dedup + `48× H200` `70B Full SFT + Sync PPO`) | Option B: Managed Cloud Fine-Tuning API (`$25/1M` Training Tokens + Hosted Adapter Surcharge) | Option C (Recommended): **`0` Dedicated Training GPUs (Reusing `24× H200` Nighttime Tidal GPUs)** + `NeMo Curator` GPU Dedup + `LoRA/DPO` + `verl` Disaggregated `GRPO` |
| :--- | :--- | :--- | :--- |
| **Target Scenario** | Isolated research labs with separate training & serving hardware budgets | Small (`<5,000` rows) non-sensitive style tweaks | **Enterprise `50B`-token domain corpus curation, format/policy alignment, and verifiable reasoning (`Text-to-SQL`, code, risk, legal)** |
| **50B-Token Curation & Dedup Time** | **`68.0 hours`** (CPU Spark MinHash disk-shuffle bottleneck; misses semantic duplicates) | Customer must pre-clean locally (uploading raw internal corpus violates data sovereignty) | **`2.4 hours` (`28.3×` faster on `8× H200` via `NeMo Curator / cuDF` GPU MinHash + SemDeDup, pruning `42.0%` boilerplate)** |
| **VRAM Footprint & Forgetting (`70B`)** | **`1,120 GB` static VRAM** (`Full SFT` requires `16B/param`, causing **`-8.2 pts`** general MMLU forgetting) | Black-box API (cannot attach internal SQL/compiler sandboxes for online RL verification) | **`LoRA (r=64) + DPO` fits on `4× H200` (`-0.1 pts` forgetting); `GRPO` drops Critic model (`-35%` VRAM vs. PPO)** |
| **RL Rollout Throughput Efficiency** | Co-located sync PPO stalls at **`31.0%` MFU** (long-tail generation stragglers block gradient steps) | Does not support custom sandbox `GRPO` | **`verl` Disaggregated Split (`16×H200 vLLM FP8` Rollout + `8×H200 FSDP` Actor) boosts throughput `2.85×` (`18h` run)** |
| **Dedicated Training Fleet & 3-Yr TCO** | **`48× H200` dedicated cluster** · **`$3.78M` 3-Yr TCO** | `0` self-hosted GPUs · **`$3.42M` 3-Yr API bill** across iterative runs | **`0× Dedicated H200` (100% reuses `24× H200` nighttime tidal pool from `#764`) · `$0.24M` 3-Yr storage/ops (`$3.54M / -93.7%` saved)** |

> **Architect's Takeaway**: Building a separate **`48× H200` training silo (`$3.78M`)** and running **`Full SFT`** on uncleaned enterprise dumps wastes `42%` of compute on duplicate boilerplate and degrades general reasoning by **`-8.2 pts`**. By borrowing the **`24× H200` nighttime tidal GPUs** freed by KEDA scale-in (`#764`) between `00:00–06:00`, enterprises run a **zero-CapEx 3-Stage Post-Training Pipeline**: **(1) `NVIDIA NeMo Curator` on `8× H200`** cleans and deduplicates `50B` raw tokens to `29B` high-signal tokens in **`2.4 hours` (`28.3×` faster than CPU Spark)**; **(2) `LoRA (r=64) + DPO` on `4× H200`** injects domain terminology and refusal boundaries in **`11 hours`** (`-94.3%` GPU-hours vs. Full SFT, zero catastrophic forgetting); and **(3) `verl` Disaggregated `GRPO` (`16× H200` `vLLM FP8` Rollout + `8× H200` `FSDP` Actor, $G=8$ group rollouts, no Critic model)** aligns verifiable SQL/code/risk reasoning **`2.85×` faster**, lifting domain accuracy by **`+14.6 pts`** while saving **`$3.54M (-93.7%)` over 3 years**.

---

## 2. Quantitative Memory & Compute Sizing (`70B` Model)

1. **Why `Full SFT` Requires `16× H200` (`1,760 GB` Total VRAM)**:
   With `BF16` weights (`2B`), `BF16` gradients (`2B`), and `FP32` AdamW master weights + momentum + variance (`12B`), static state consumes $70\text{B} \times 16\text{ B} = \mathbf{1,120\text{ GB}}$, plus `480 GB` activations (`16K` context) and `160 GB` communication buffers = **`1,760 GB`** (`16× H200` with `ZeRO-3 / FSDP`).
2. **Why `LoRA (r=64) + DPO` Fits on `4× H200` (`340 GB` Total VRAM)**:
   Freezing the `70B` base model (`140 GB` BF16 / `70 GB` FP8) and training only `0.6%` adapter parameters shrinks optimizer states from `840 GB` to **`5.0 GB`**, completing in `44 GPU-hours` vs. `768 GPU-hours` (`-94.3%`).
3. **Why `verl` Disaggregated `GRPO` Achieves `2.85×` Higher Throughput**:
   - **Critic-Free Group Advantage (`-35%` VRAM)**: Normalizing rewards across $G=8$ sampled outputs per prompt ($A_i = (r_i - \mu_r)/\sigma_r$) eliminates the `70B` Critic model required by PPO.
   - **Disaggregated `vLLM FP8` Rollout (`16× H200`) + `FSDP` Actor (`8× H200`)**: Prevents long-tail `8K`-token generation stragglers from idling FSDP training GPUs and shares 100% of prompt Prefix KV across all $G=8$ group rollouts.

---

## 3. Decision Matrix & Pre-Production Checklist

| Paradigm | When to Use | Minimum GPUs (`70B`) | Compute Cost (`GPU-Hours`) | General MMLU Drift | Domain Accuracy Gain |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. `RAG` (`#759`)** | Frequently changing facts, live inventory, citations | Serving pool | `0` training | `0.0 pts` | `+18.0 pts` (factual) |
| **2. `LoRA (r=64) + DPO`** | Domain jargon, JSON schema compliance, tone/safety | **`4× H200`** | **`44 GPU-h`** | **`-0.1 pts`** | **`+9.3 pts`** |
| **3. `verl` Disaggregated `GRPO`** | Verifiable multi-step logic (`Text-to-SQL`, code, math, risk) | **`24× H200` (Tidal)** | **`432 GPU-h`** | **`+0.4 pts`** | **`+14.6 pts`** |
| **4. `Full SFT` (`ZeRO-3`)** | Continual pre-training (CPT) on a new human language | `16–48× H200` | `768+ GPU-h` | `-8.2 pts` | `+6.2 pts` |

- **Pre-Production Checklist**:
  - [ ] Run `NeMo Curator` GPU MinHash LSH (`Jaccard ≥ 0.80`) + Embedding SemDeDup (`Cosine ≥ 0.92`) before any SFT/CPT run.
  - [ ] Mix **`10–15%` general instruction/math/code replay data** into domain LoRA datasets to prevent capability regression.
  - [ ] Use **Hierarchical Gated Rewards** in `GRPO` (`syntax_valid == 1` gate before granting partial execution/formatting credit) to prevent reward hacking.
