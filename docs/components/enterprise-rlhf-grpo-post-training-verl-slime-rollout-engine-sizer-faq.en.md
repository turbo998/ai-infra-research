# Enterprise RLHF / GRPO Post-Training & Reasoning Rollout Engine Sizer Guide: `Synchronous FSDP` vs. `Disaggregated Actor-Learner` vs. `veRL HybridEngine + Slime Async Partial Rollout` (#798)

> **Language / 语言**: [简体中文](./enterprise-rlhf-grpo-post-training-verl-slime-rollout-engine-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/rlhf-grpo-post-training-verl-slime-rollout-engine-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-rlhf-grpo-post-training-verl-slime-rollout-engine-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-rlhf-grpo-post-training-verl-slime-rollout-engine-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_rlhf_grpo_post_training_verl_slime_rollout_engine_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise RLHF/GRPO Post-Training veRL HybridEngine & Slime Async Partial Rollout Sizer Summary](../../assets/svg/enterprise-rlhf-grpo-post-training-verl-slime-rollout-engine-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | Option A: Legacy Sync `HF/FSDP` Generate | Option B: Physically Disaggregated Pools (`64 Rollout + 64 Learner`) | Option C: Synchronous `veRL 3D-HybridEngine` (`1.8s` Reshard · Sync Barrier) | Option D: **`veRL / Slime` HybridEngine + `G=16` Group Prefix KV Reuse + `Async Partial Rollout`** ✅ |
|---|---|---|---|---|
| **Target Post-Training Workload** | Reasoning/Coding **GRPO** on `128× H200` ($G=16$ samples/prompt, `6K` mean / `32K` tail CoT length, `50B` rollout tokens/run, 6 runs over 3 years) | Same (splits fleet into static Rollout and Learner sub-clusters) | Same (all `128` GPUs run `vLLM/SGLang` rollout, then reshard in-memory in `1.8s` to `FSDP2` learner) | Same (adds `RadixAttention` shared-prompt KV across all $G=16$ branches + `P85` async partial-rollout cutoff) |
| **Rollout Share & Long-Tail Straggler Bubble** | `86.4%` rollout time · **`68.5%` bubble** | `74.2%` rollout time · **`54.0%` bubble** | `78.5%` rollout time · **`62.0%` bubble** (127 GPUs wait for 1 `32K` trajectory) | `52.0%` rollout time · **`8.4%` bubble ✅** (`-91.2%` group prefill FLOPs) |
| **Weight Sync Resharding Overhead** | `0 s` (but unoptimized decode is `5×` slower) | `14.5 s` (cross-pool RDMA broadcast) | **`1.8 s`** (in-memory zero-redundancy reshard) | **`1.8 s` ✅** (with on-the-fly `BF16 ➔ FP8` rollout quantization) |
| **End-to-End Throughput & Wall-Clock per Run** | `20,400 tok/s` · **`28.4 days / run`** | `38,100 tok/s` · **`15.2 days / run`** | `54,600 tok/s` · **`10.6 days / run`** | **`84,000 tok/s` (`4.12×` speedup) · `6.9 days / run` ✅** |
| **3-Year Total Post-Training TCO (6 Runs)** | **`$4.49M`** | **`$2.40M`** | **`$1.68M`** | **`$1.09M` (Saves `$3.40M / -75.7%` over 3 years)** |

---

## 2. Core Architectural Deep Dive: Why `32K` CoT Rollouts Starve Synchronous GRPO & How `Async Partial Rollout` Fixes It

### Q1: Why do `62%` of GPU cycles vanish in synchronous `veRL` when training `32K` reasoning models?
While **`veRL 3D-HybridEngine`** eliminates dual-pool idle waste via **`1.8s` in-memory `FSDP2 ⇄ vLLM TP=8` weight resharding**, synchronous GRPO steps still block until every trajectory in the batch finishes. When mean CoT length is `6,000` tokens but the `P99` reasoning trace hits `32,768` tokens (`5.4×` longer), `90%+` of GPUs sit idle waiting for the last few trajectories.

### Q2: How do `G=16` Group Prefix KV Caching and `Slime / Async Partial Rollout` deliver a `4.12×` end-to-end speedup?
1. **`G=16` Group Prefix KV Reuse (`-91.2%` Prefill FLOPs)**: Computes the prompt KV Cache once per question and forks `16` decode branches via `SGLang RadixAttention`.
2. **Asynchronous Partial Rollout (`62.0% ➔ 8.4%` Bubble)**: Triggers the learner step as soon as **`85%` of trajectories finish (`P85` length cutoff)**. Unfinished `>12K` trajectories pause with their KV Cache preserved in Pinned DDR5 and resume generation in Step $t+1$ under the updated policy (corrected via **Dual-Clip Importance Sampling**), cutting wall-clock time per `50B-token` run from `28.4 days` to **`6.9 days` (`-$3.40M / -75.7%`)**.

---

## 3. Quantitative Decision Matrix (`128× H200` · `50B` Rollout Tokens/Run · `G=16`)

| Metric | Option A: Sync `HF/FSDP` | Option B: Disaggregated `64+64` | Option C: Sync `veRL Hybrid` | Option D: **`veRL / Slime` Async Partial Rollout** ✅ |
|---|---|---|---|---|
| **Weight Sync Latency** | `0 s` | `14.5 s` | **`1.8 s`** | **`1.8 s` (`BF16 ➔ FP8` Rollout)** |
| **$G=16$ Group Prompt KV Reuse** | `0%` | `0%` | `85.0%` | **`91.2%` ✅** |
| **Long-Tail Rollout Bubble (`%`)** | `68.5%` ❌ | `54.0%` ❌ | `62.0%` ❌ | **`8.4%` ✅** |
| **Effective Throughput (`tok/s`)** | `20,400` | `38,100` | `54,600` | **`84,000` ✅ (`4.12×`)** |
| **Wall-Clock per `50B` Run** | `28.4 days` | `15.2 days` | `10.6 days` | **`6.9 days` ✅** |
| **3-Year TCO (6 Major Runs)** | `$4.49M` | `$2.40M` | `$1.68M` | **`$1.09M` (Saves `$3.40M / -75.7%`)** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Standardize on `veRL 3D-HybridEngine` or `Slime` with `1.8s` In-Memory Weight Resharding**: Never run autoregressive GRPO rollouts inside native `FSDP` forward loops.
- [ ] **2. Enable `P85` Async Partial Rollout Cutoff with Dual-Clip Importance Sampling**: Prevent `32K` long-tail reasoning chains from stalling the entire `128-GPU` cluster.
- [ ] **3. Offload Code/Math Reward Verification to `110ms` `Firecracker CoW` MicroVMs (`#789`)**: Never execute untrusted model-generated code on GPU host CPUs.
