# Enterprise Confidential AI & GPU TEE Selection: Unoptimized PCIe Bounce vs. H200 PPCIE + Coalesced DMA Sizer

> **Target Audience**: **Cloud & AI Solution Architects** designing zero-trust regulated inference platforms (financial underwriting, healthcare genomics, sovereign cloud workloads) where neither the cloud provider nor host root administrators may inspect proprietary model weights or customer prompts. This guide compares **unoptimized Confidential Computing (`-48.0%` throughput penalty due to per-kernel PCIe bounce-buffer encryption and CPU-routed `TP=4` collectives, inflating a `34× H200` workload to `64× H200` = `$4.61M`) vs. a tuned `AMD SEV-SNP / Intel TDX + NVIDIA H200/Blackwell PPCIE (Protected PCIe + Encrypted NVLink) + Full-Step CUDA Graph + Coalesced DMA` architecture**, cutting the Confidential AI performance tax from `48.0%` down to **`5.8%` (`94.2%` of bare-metal throughput!)** and shrinking the fleet from `64× H200` (`$4.61M`) to **`36× H200` (`$2.59M`, saving `$2.02M / -43.8%`)**.
> - **中文伴侣版本 (Chinese Companion)**: [企业级机密计算大模型推理（Confidential AI / GPU TEE）选型指南](./enterprise-confidential-ai-gpu-tee-h200-ppcie-nvlink-encryption-tco-sizer-faq.md)
> - **Interactive H5 Learning Lab (`#497`)**: [confidential-ai-gpu-tee-h200-ppcie-encryption-lab.html](../h5/confidential-ai-gpu-tee-h200-ppcie-encryption-lab.html)
> - **Standalone HTML Sizer**: [enterprise-confidential-ai-gpu-tee-h200-ppcie-nvlink-encryption-tco-sizer.html](../reports/enterprise-confidential-ai-gpu-tee-h200-ppcie-nvlink-encryption-tco-sizer.html)
> - **7-Card 4:5 Visual Deck**: [enterprise-confidential-ai-gpu-tee-h200-ppcie-nvlink-encryption-tco-sizer-cards.html](../reports/enterprise-confidential-ai-gpu-tee-h200-ppcie-nvlink-encryption-tco-sizer-cards.html)

![Enterprise Confidential AI GPU TEE Summary](../../assets/svg/enterprise-confidential-ai-gpu-tee-h200-ppcie-nvlink-encryption-tco-sizer-faq-summary.svg)

---

## 1. Executive Summary (`300 QPS` Zero-Trust Regulated `70B FP8` Inference)

| Metric | ⛔ Anti-Pattern: Unbatched PCIe Bounce TEE (No `PPCIE` / Eager Kernels) | ☁️ Option A: Single-GPU Confidential Container (`≤14B` Models Only) | ✅ Option B (Recommended Multi-GPU TEE): `SEV-SNP/TDX + H200 PPCIE + CUDA Graph + Coalesced DMA` | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Confidential TEE Throughput Penalty** | `-48.0%` (`52.0%` of bare-metal speed) | `-12.0%` (Single-GPU only) | **`-5.8%` (`94.2%` of bare-metal throughput!)** | **Eliminates `88%` of TEE tax** |
| **Multi-GPU `TP=4/8` Collective Path** | ⛔ Bounced through CPU `SWIOTLB` buffers | Unsupported | **✅ `PPCIE` SPDM-authenticated direct NVLink encryption** | **Zero CPU collective bounce** |
| **Security & Attestation Scope** | Encrypted RAM | Encrypted RAM + Single GPU | **CPU (`SEV-SNP/TDX`) + PCIe/NVLink (`AES-GCM-256`) + HBM Firewall + Dual `NRAS` SKR** | **Zero-operator-access security** |
| **Required Fleet & 3-Year TCO** | `64× H200` (**`$4.61M`**) | N/A | **`36× H200` (`$2.59M`)** | **Saves `$2.02M` (`-43.8%` / `28` GPUs)** |

---

## 2. Production Landing Checklist

- [ ] **Enable Multi-GPU `PPCIE` Mode**: Configure Protected PCIe (`PPCIE`) across all 8 GPUs and NVSwitches so `TP=4/8` collectives remain inside the hardware-authenticated NVLink domain;
- [ ] **Enforce Full-Step `CUDA Graphs` & Batch `≥32`**: Capture decode steps into a single CUDA Graph to amortize the `~18μs` `AES-GCM-256` PCIe command-submission header across an entire layer forward pass;
- [ ] **Dual CPU + GPU Remote Attestation (`SKR`)**: Release encrypted model weight keys from KMS (`Azure Key Vault Managed HSM`) only after verifying both the `SEV-SNP/TDX` CPU report and the `NVIDIA NRAS` GPU attestation token.
