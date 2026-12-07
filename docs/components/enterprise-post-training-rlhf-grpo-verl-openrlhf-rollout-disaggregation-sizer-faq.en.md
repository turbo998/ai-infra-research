# Enterprise Post-Training & GRPO RLVR Platform Selection: Naive FSDP Rollout vs. veRL / OpenRLHF / slime Disaggregated vLLM Rollout Sizer

> **Target Audience**: **Cloud & AI Solution Architects** designing enterprise post-training platforms for domain adaptation (`SFT`, `DPO`) and Reinforcement Learning with Verifiable Rewards (`GRPO RLVR` for coding, Text-to-SQL, and policy reasoning agents). This guide compares **synchronous `FSDP (ZeRO-3)` rollout generation (`58.5%` long-tail CoT straggler idle bubble, `22.4%` MFU) vs. production RLVR frameworks (`veRL`, `OpenRLHF`, `slime`) using `vLLM V1 / SGLang FP8` Rollout Engines (`16× H200` with $G=8$ shared Prompt Prefix Cache + Async Partial-Rollout Continuation) + `16× H200` `FSDP2` Learners**, proving how disaggregated rollout + async straggler continuation speeds up rollout generation **`4.2×`**, lifts cluster MFU to **`58.6%`**, and shrinks the required post-training fleet from `64× H200` (`$4.61M`) to **`32× H200` (`$2.30M`, saving `$2.31M / -50.0%`)**.
> - **中文伴侣版本 (Chinese Companion)**: [企业级大模型私有化持续后训练（Post-Training: SFT / DPO / GRPO RLVR）平台选型指南](./enterprise-post-training-rlhf-grpo-verl-openrlhf-rollout-disaggregation-sizer-faq.md)
> - **Interactive H5 Learning Lab (`#489`)**: [post-training-rlhf-grpo-verl-rollout-disaggregation-lab.html](../h5/post-training-rlhf-grpo-verl-rollout-disaggregation-lab.html)
> - **Standalone HTML Sizer**: [enterprise-post-training-rlhf-grpo-verl-openrlhf-rollout-disaggregation-sizer.html](../reports/enterprise-post-training-rlhf-grpo-verl-openrlhf-rollout-disaggregation-sizer.html)
> - **7-Card 4:5 Visual Deck**: [enterprise-post-training-rlhf-grpo-verl-openrlhf-rollout-disaggregation-sizer-cards.html](../reports/enterprise-post-training-rlhf-grpo-verl-openrlhf-rollout-disaggregation-sizer-cards.html)

![Enterprise Post-Training GRPO RLVR Architecture Summary](../../assets/svg/enterprise-post-training-rlhf-grpo-verl-openrlhf-rollout-disaggregation-sizer-faq-summary.svg)

---

## 1. Executive Summary (`70B` Domain Model `GRPO RLVR` · $G=8$ Group Samples · Up to `16K` CoT Rollouts)

| Metric | ⛔ Anti-Pattern: Synchronous `FSDP ZeRO-3` Rollout + Barrier Wait | ☁️ Option A: Offline `SFT + DPO` (`LLaMA-Factory`) | ✅ Option B (Recommended RLVR): `veRL / OpenRLHF / slime` (`16×H200 vLLM FP8 Rollout + 16×H200 FSDP2 Learner`) | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Long-Tail CoT Straggler Idle Bubble** | `58.5%` (90% finish at `2K`, waiting on `16K` tail) | `<5%` (Offline sequence packing) | **`6.2%` (Async Partial-Rollout pauses & resumes long trajectories across steps)** | **`-89.4%` straggler waste** |
| **Autoregressive Rollout Speedup** | `1.0×` (`ZeRO-3` `All-Gather` per generated token!) | N/A | **`4.2×` (`TP=4 vLLM FP8` resharding + $G=8$ shared Prompt Prefix Cache)** | **`4.2×` faster rollout** |
| **Cluster Effective MFU** | `22.4%` | `54.0%` | **`58.6%` (Critic-free `GRPO` saves `50%` memory vs. PPO)** | **`2.62×` higher MFU** |
| **Post-Training Fleet & 3-Year TCO** | `64× H200` (**`$4.61M`**) | `16× H200` (Static SFT/DPO only) | **`32× H200` (`$2.30M`, or `$0` on `#859` nighttime borrowed GPUs)** | **Saves `$2.31M` (`-50.0%`)** |

---

## 2. Production Landing Checklist

- [ ] **Never Run `model.generate()` Directly Under `FSDP ZeRO-3`**: Use `veRL 3D-HybridEngine`, `OpenRLHF`, or `slime` to reshard weights into `TP=4/8` `vLLM / SGLang FP8` engines with Prefix Caching enabled across all $G=8$ group samples;
- [ ] **Async Partial-Rollout Continuation**: Decouple Rollout Actors (`16× H200`) from FSDP2 Learners (`16× H200`) and carry over unfinished `16K` CoT trajectories across training step boundaries (`58.5% → 6.2%` bubble);
- [ ] **Critic-Free `GRPO` + CPU Verifier Sandboxes (`#872`)**: Replace the `70B` PPO Critic model with group-normalized verifiable rewards executed in `120ms` Firecracker CPU sandboxes.
