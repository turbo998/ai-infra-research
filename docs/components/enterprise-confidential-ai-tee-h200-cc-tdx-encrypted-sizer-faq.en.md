# Enterprise Confidential AI, Zero-Trust GPU TEE (`Intel TDX + NVIDIA H200 CC-On`) & Encrypted Model IP Sizing Guide: `Homomorphic/MPC` vs. `Naive CC-On (-34% Penalty)` vs. `On-GPU Sampling + Coalesced DMA (-5.8% Overhead)`

> **Language / 语言**: [简体中文](./enterprise-confidential-ai-tee-h200-cc-tdx-encrypted-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/confidential-ai-tee-h200-cc-tdx-encrypted-lab.html) · [🧮 HTML Interactive Sizer](../reports/enterprise-confidential-ai-tee-h200-cc-tdx-encrypted-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-confidential-ai-tee-h200-cc-tdx-encrypted-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_confidential_ai_tee_h200_cc_tdx_encrypted_sizer/README.md)

![Enterprise Confidential AI & Zero-Trust GPU TEE Summary](../../assets/svg/enterprise-confidential-ai-tee-h200-cc-tdx-encrypted-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Read)

| Dimension | Option A: Pure Cryptographic `FHE / MPC` | Option B: Naive `NVIDIA H200 CC-On` (Default Unbatched Transfers + CPU Logits Sampling) | Option C (Recommended): **`Intel TDX / AMD SEV-SNP` + `NVIDIA H200 CC-On` + `100% On-GPU Token Sampling` + `4MB Coalesced Encrypted DMA`** |
| :--- | :--- | :--- | :--- |
| **Target Scenario** | Tiny `<10M`-param linear models (unusable for LLMs) | Untuned Confidential VM deployments (`Azure ND H200 v5 CC`) | **Quantitative hedge funds, clinical genomics, sovereign cloud workloads, and ISVs protecting `$50M` proprietary model weights on customer premises (`300 QPS`)** |
| **Host Root & Hypervisor Protection** | Cryptographic | `100%` Hardware TEE isolation (`TDX` RAM + `H200` HBM firewall) | **`100%` Hardware-Attested Zero-Trust (`0.0%` plaintext weight, prompt, or KV exposure to host OS, hypervisor, or cold-boot probes)** |
| **Confidential Computing Throughput Penalty** | **`>1,000×` slower (`45s/tok`)** | **`-34.0%` throughput loss** (`9.2MB/step` logits copied across `AES-GCM-256` `SWIOTLB` bounce buffers) | **`-5.8%` overhead (`94.2%` of bare-metal throughput — cutting TEE penalty by `-28.2 pts`!)** |
| **GPU Fleet for `300 QPS` & 3-Yr TCO** | Unviable | **`48× H200`** · **`$3.78M` 3-Yr TCO** | **`32× H200` (`-33.3%` GPUs) · `$2.52M` 3-Yr TCO (`$1.26M / -33.3%` saved vs. naive `CC-On`)** |

> **Architect's Takeaway**: Enabling **`Intel TDX` + `NVIDIA H200 Confidential Computing (CC-On)`** protects both customer prompts from cloud hypervisors and proprietary ISV model weights from customer root admins. However, out-of-the-box `CC-On` suffers a **`-34.0%` throughput drop** because every PCIe transfer must pass through an `AES-GCM-256` encrypted `SWIOTLB` bounce buffer (`9.23 MB/step` of vocabulary logits copied at `B=36`). By keeping **all Top-P/Top-K sampling, repetition penalties, and `XGrammar` bitmasks 100% inside GPU HBM3e** (returning only `144 bytes/step` of 4-byte token IDs over PCIe—a **`-99.998%` payload reduction**) and coalescing input prompts into `4 MB` pre-pinned staging buffers, architects slash TEE encryption overhead from `34.0%` to **`5.8%`**, shrinking a `300 QPS` Confidential AI cluster from `48× H200` to **`32× H200` (`-33.3%`)** and saving **`$1.26M` over 3 years**.

---

## 2. Quantitative PCIe Bounce-Buffer Math & Checklist

1. **Why On-GPU Sampling Eliminates `99.998%` of Encrypted PCIe Traffic**:
   At vocabulary size $V = 128,256$ (`256.5 KB` BF16 per sequence) and batch size $B = 36$, copying raw logits to CPU for sampling transfers **`9.23 MB` per decode step** (`6.5ms` `AES-GCM` bounce latency). Sampling on-GPU transfers only $36 \times 4\text{ B} = \mathbf{144\text{ Bytes/step}}$ (`0.18ms`), recovering **`+28.2 pts`** of throughput.
2. **Pre-Production Checklist**:
   - [ ] Enforce dual hardware remote attestation (`Intel TDX Quote` + `NVIDIA NRAA SPDM token`) before KMS releases the `AES-XTS-256` model weight decryption key into enclave memory.
   - [ ] Ban all CPU-side `LogitsProcessor` callbacks so logits never cross the PCIe bus.
   - [ ] Enable `Protected PCIe (PPCIE)` with pre-generated AES-GCM counter masks for `TP=8` multi-GPU NVLink inference.
