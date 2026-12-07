# Enterprise Multi-Tenant Fine-Tuning & Multi-LoRA Serving Selection: Dedicated Deployments vs. Shared vLLM V1 + S-LoRA BGMV Pool Sizer

> **Target Audience**: **Cloud & AI Solution Architects** designing multi-tenant SaaS customization platforms, domain-adapted enterprise assistants, and multi-skill agent fleets. This guide compares **merged per-tenant deployments (`merge_and_unload`) and dedicated cloud custom-model endpoints vs. a shared `vLLM V1 + S-LoRA Unified Paging + BGMV` pool**, proving why deploying dedicated `4× H200` `70B` instances for `24` concurrently active tenants (out of `120` fine-tuned LoRA adapters at `400 QPS` aggregate) duplicates the `70 GB` base weights `24` times and burns `96× H200` GPUs (`$6.91M`), whereas **keeping rank-`32` LoRAs unmerged (`180 MB` each) on a shared `24× H200` pool with `32` HBM hot slots and `120` Host Pinned DDR5 warm slots (`2.4ms` PCIe Gen5 swap)** cuts the fleet to **`24× H200` (`$1.73M`, saving `$5.18M / -75.0%`)**.
> - **中文伴侣版本 (Chinese Companion)**: [企业级多租户微调与百 LoRA 并发推理（Multi-LoRA Serving）选型指南](./enterprise-multi-lora-serving-cloud-dedicated-vs-vllm-slora-bgmv-pool-sizer-faq.md)
> - **Interactive H5 Learning Lab (`#477`)**: [multi-lora-serving-cloud-vs-vllm-slora-bgmv-pool-lab.html](../h5/multi-lora-serving-cloud-vs-vllm-slora-bgmv-pool-lab.html)
> - **Standalone HTML Sizer**: [enterprise-multi-lora-serving-cloud-dedicated-vs-vllm-slora-bgmv-pool-sizer.html](../reports/enterprise-multi-lora-serving-cloud-dedicated-vs-vllm-slora-bgmv-pool-sizer.html)
> - **7-Card 4:5 Visual Deck**: [enterprise-multi-lora-serving-cloud-dedicated-vs-vllm-slora-bgmv-pool-sizer-cards.html](../reports/enterprise-multi-lora-serving-cloud-dedicated-vs-vllm-slora-bgmv-pool-sizer-cards.html)

![Enterprise Multi-LoRA Serving Architecture Summary](../../assets/svg/enterprise-multi-lora-serving-cloud-dedicated-vs-vllm-slora-bgmv-pool-sizer-faq-summary.svg)

---

## 1. Executive Summary (`120` Tenant LoRAs · `24` Concurrently Active · `400 QPS` Aggregate on `70B FP8`)

| Metric | ⛔ Anti-Pattern: Merged Weights (`W = W_base + BA`) Dedicated per Tenant | ☁️ Option A: Managed Cloud Custom Model Endpoints | ✅ Option B (Recommended ≥`2` Tenants): Shared `vLLM V1 + S-LoRA + BGMV` Pool | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Total Base Weight HBM Across Fleet** | `24 replicas × 70 GB = 1,680 GB` | Managed per deployed unit | **`6 replicas × 70 GB = 420 GB` + `32×180MB` hot LoRAs** | **`-73.0%` weight HBM** |
| **Cold Tenant Adapter Swap Latency** | `18,000 ms` (Full `70 GB` checkpoint reload) | `300 ms–2,000 ms` | **`2.4 ms` (`180 MB` PCIe Gen5 DMA from Host Pinned DDR5)** | **`7,500×` faster hot-swap** |
| **Cross-Tenant Continuous Batching** | `0%` (Isolated endpoints average `21.5%` util) | Supported on multi-adapter tiers | **`91.5%` (Shared `XW_base` GEMM + `BGMV` `X(A_i B_i)`)** | **4.2× higher GPU utilization** |
| **Total GPU Fleet (`H200`)** | `24 × 4 = 96× H200` | Serverless / Dedicated | **`6 × 4 = 24× H200`** | **`-72× H200` (`-75.0%` GPUs)** |
| **3-Year GPU TCO** | **`$6.91M`** | `$2.80M–$7.50M` | **`$1.73M`** | **Saves `$5.18M` (`-75.0%`)** |

---

## 2. Production Landing Checklist

- [ ] **Never Blindly Merge Multi-Tenant LoRAs**: Keep rank-`16/32` adapters unmerged (`~180 MB`) whenever `≥2` tenants share a foundation model; merge weights only for a single tenant sustaining `>65 QPS` dedicated load;
- [ ] **2-Tier HBM + Pinned DDR5 LoRA Cache**: Configure `vLLM --enable-lora --max-loras 32 --max-cpu-loras 120` to keep all `120` adapters pinned in Host DDR5 (`2.4ms` swap);
- [ ] **Affinity Gateway Routing**: Route `lora_id` via bounded-load consistent hashing at the AI Gateway to maintain `>98.5%` HBM adapter hit rates.
