# Enterprise Long-Context (`128K–1M`) & Multimodal Inference Cluster Selection Guide: `NVIDIA Dynamo EPD + Mooncake` vs. `SGLang` vs. `vLLM V1` vs. `TensorRT-LLM` (`#949`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-long-context-multimodal-cluster-selection-949-faq.md`)](enterprise-long-context-multimodal-cluster-selection-949-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#564`)**: **[Open Multimodal Visual Token Calculator, EPD 3-Way Split & 128K–1M Cluster Selection H5 Lab](../h5/long-context-multimodal-cluster-selection-949-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-long-context-multimodal-cluster-selection-949-sizer.html](../reports/enterprise-long-context-multimodal-cluster-selection-949-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-long-context-multimodal-cluster-selection-949-cards.html](../reports/enterprise-long-context-multimodal-cluster-selection-949-cards.html)**
> 🔗 **Related Deep Dives**: [Multimodal VLM EPD (`#925`)](enterprise-multimodal-vlm-anyres-visual-token-epd-disaggregation-925-faq.en.md) · [2D USP Long Context (`#922`)](enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-faq.en.md)

![Enterprise Long-Context & Multimodal Cluster Selection Summary](../../assets/svg/enterprise-long-context-multimodal-cluster-selection-949-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Heterogeneous `EPD` 3-Way Disaggregation (`8× L40S Encoder + 12× H100 Prefill + 12× H200 Decode = 32 GPUs` vs. `88× H200` Monolithic, Saving `-$4.22M / -66.6%`)**:
   - **Encoder Pool (`8× L40S`, `TP=1`)**: Offloads the `0.6B ViT` vision encoder from `TP=8 H200` nodes (eliminating the **`38.4%` TP barrier bubble**) and caches image embeddings by `SHA-256`;
   - **Prefill Pool (`12× H100`, `2D USP = Ulysses=8 × ZigZag-Ring`)**: Reuses compute-dense `H100` GPUs (`1,979 TFLOPS`) to complete `128K` multimodal Prefill in **`540 ms`** (`0%` causal bubble);
   - **Decode Pool (`12× H200` + `Mooncake L2 Host DDR5`)**: Holds `P99 ITL` at **`11.6 ms`** while restoring evicted `128K` multi-turn KV caches from Pinned Host DDR5 in **`48 ms` (`100×` faster than `4.8s` $O(S^2)$ recomputation)**.

| Metric (`100 QPS @ 128K` Multimodal Document/Chart QA) | ⛔ Monolithic Colocated (`88× H200`) | ⚠️ Homogeneous PD Split (`56× H200`) | ✅ Heterogeneous `EPD` (`8×L40S + 12×H100 + 12×H200` + `L2 DDR5`) | Architect Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **`0.6B ViT` TP Barrier Bubble** | `38.4%` (`TP=8` overhead) | `38.4%` | **`0.0%` (`8× L40S TP=1` + `SHA-256` embedding cache)** | **Frees flagship GPUs** |
| **`128K` `P99 TTFT` (Fresh / L2 Resume)** | `3,450 ms` / `4,800 ms` | `1,120 ms` / `1,120 ms` | **`540 ms` (`2D USP`) / `48 ms` (`L2 DDR5` zero-copy restore)** | **`6.4×–100×` faster TTFT** |
| **Streaming `P99 ITL`** | `62.0 ms` | `12.2 ms` | **`11.6 ms`** | **Zero Decode stalls** |
| **3-Year Fleet & Total TCO** | `88× H200` (`$6.34M`) | `56× H200` (`$4.03M`) | **`32 GPUs` (`$2.12M` incl. L2 DDR5 pool)** | **Saves `$4.22M (-66.6%)`** |

---

## ⚖️ 2. Long-Context & Multimodal Serving Stack Selection Matrix

| Stack | `EPD` 3-Way Disaggregation | `128K–1M` `2D USP` & `MLA` | Multimodal Prefix & L2 KV Tiering | Primary Enterprise Fit |
| :--- | :--- | :--- | :--- | :--- |
| **`NVIDIA Dynamo + Mooncake`** | **⭐⭐⭐⭐⭐ Native `NIXL` EPD** | **⭐⭐⭐⭐⭐** | **⭐⭐⭐⭐⭐ Native RDMA/DDR5 pool** | **Heterogeneous `L40S+H100+H200` multimodal clusters** |
| **`SGLang`** | ⭐⭐⭐⭐ | **⭐⭐⭐⭐⭐ Best on MLA/MoE** | **⭐⭐⭐⭐⭐ Radix image-token tree** | High-QPS multimodal agents & `Qwen2.5-VL / DeepSeek` |
| **`vLLM V1`** | ⭐⭐⭐⭐ (`NixlConnector`) | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ (`LMCache / CacheBlend`) | Broadest 50+ VLM model coverage & modular RAG reuse |
| **`TensorRT-LLM`** | ⭐⭐⭐⭐ (Triton Ensemble) | **⭐⭐⭐⭐⭐ Fastest FP8/NVFP4** | ⭐⭐⭐ | Single-model ultra-low-latency 128K pipelines |

---

## ✅ 3. Pre-Production Checklist

- [ ] Decouple the `0.6B ViT` encoder onto `TP=1 L40S` nodes with `SHA-256` embedding caching;
- [ ] Deploy `2D USP` (`Intra-Node Ulysses × Cross-Node ZigZag-Ring`) + `L2 Pinned Host DDR5` KV tiering for all `≥ 64K` multi-turn workloads.
