# Enterprise Post-Training & `GRPO RLVR` Platform Selection (`veRL` vs. `slime` vs. `OpenRLHF` vs. `TRL`) & Disaggregated Rollout Sizer (`#953`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-post-training-grpo-verl-openrlhf-slime-953-faq.md`)](enterprise-post-training-grpo-verl-openrlhf-slime-953-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#568`)**: **[Open GRPO G=8 Rollout Bubble Calculator, veRL vs. slime vs. OpenRLHF Matrix & Fleet Sizer H5 Lab](../h5/post-training-grpo-verl-openrlhf-slime-953-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-post-training-grpo-verl-openrlhf-slime-953-sizer.html](../reports/enterprise-post-training-grpo-verl-openrlhf-slime-953-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-post-training-grpo-verl-openrlhf-slime-953-cards.html](../reports/enterprise-post-training-grpo-verl-openrlhf-slime-953-cards.html)**
> 🔗 **Related Deep Dives**: [Post-Training Foundation (`#874`)](enterprise-post-training-rlhf-grpo-verl-openrlhf-rollout-disaggregation-sizer-faq.en.md)

![Enterprise Post-Training & GRPO RLVR Selection Summary](../../assets/svg/enterprise-post-training-grpo-verl-openrlhf-slime-953-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Synchronous `GRPO` Rollouts Waste `77.6%` of GPU Compute (`58.5%` Long-Tail Straggler Bubble)**:
   - Autoregressive Actor rollout generation consumes **`72%+` of total RL step time**, and waiting synchronously for the longest `16K` `<think>` trajectory in a batch leaves `90%` of GPUs idle (`22.4%` MFU, requiring `64× H200 = $4.61M`).
2. **Two-Pillar Fix (`vLLM/SGLang FP8 G=8 Shared-Prefix Rollout` + `Async Partial Rollout` = `32× H200`, Saving `-$2.31M / -50.0%`)**:
   - Sharing the prompt prefix across $G=8$ group samples in `SGLang / vLLM V1` with dynamic `FP8` weights accelerates rollout generation **`4.2×`**, while **Asynchronous Partial Rollout (`slime / veRL`)** carries unfinished long-tail trajectories into step $t+1$ — crushing the straggler bubble from `58.5%` to **`6.2%`** and lifting MFU from `22.4%` to **`58.6%`**.

| Framework | Architecture Pattern | `16K–64K` Long-CoT Bubble Mitigation | Large MoE (`235B/671B`) Support | Best Enterprise Fit |
| :--- | :--- | :--- | :--- | :--- |
| **`veRL` (ByteDance)** | **3D-HybridEngine Zero-Redundancy Resharding** | **⭐⭐⭐⭐⭐** | **⭐⭐⭐⭐⭐** | **Standard `32–256` GPU enterprise RL platform** |
| **`slime` (THUDM / SGLang)** | **Native SGLang + Async Partial Rollout** | **⭐⭐⭐⭐⭐ Best (`6.2%` bubble)** | **⭐⭐⭐⭐⭐ Native `DeepEP` MoE** | **`DeepSeek 671B` & long-horizon `16K+` CoT RLVR** |
| **`OpenRLHF` (Ray + vLLM)** | **Ray Disaggregated Actor/Learner Pools** | ⭐⭐⭐⭐ | ⭐⭐⭐ (`≤70B` Dense) | Rapid `7B–70B` code/math RLVR prototyping |
| **`TRL` (HuggingFace)** | Single-loop synchronous | ⭐⭐ | ⭐⭐ | Single-node `≤8` GPU SFT / DPO |

---

## ✅ 2. Pre-Production Checklist

- [ ] Use **`GRPO + Verifiable Sandbox Rewards (RLVR)`** instead of PPO to eliminate the `70B Critic` and `70B Reward` models (`-50%` weight VRAM);
- [ ] Enable $G=8$ `Radix Prefix Caching` + online `FP8` rollout quantization + `Async Partial Rollout`.
