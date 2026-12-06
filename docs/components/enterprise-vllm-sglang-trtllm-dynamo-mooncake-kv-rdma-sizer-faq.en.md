# Enterprise LLM Serving Engine (`vLLM v1` vs. `SGLang` vs. `TensorRT-LLM`) & PD Disaggregation Cross-Node `GPUDirect RDMA` KV Bandwidth Sizing Guide (`NVIDIA Dynamo / Mooncake`)

> **Language / 语言**: [简体中文](./enterprise-vllm-sglang-trtllm-dynamo-mooncake-kv-rdma-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/vllm-sglang-trtllm-dynamo-mooncake-kv-rdma-lab.html) · [🧮 HTML Interactive Sizer](../reports/enterprise-vllm-sglang-trtllm-dynamo-mooncake-kv-rdma-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-vllm-sglang-trtllm-dynamo-mooncake-kv-rdma-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_vllm_sglang_trtllm_dynamo_mooncake_kv_rdma_sizer/README.md)

![Enterprise LLM Serving Engine & PD Disaggregation KV RDMA Summary](../../assets/svg/enterprise-vllm-sglang-trtllm-dynamo-mooncake-kv-rdma-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Read)

| Dimension | Option A: Colocated Continuous Batching (Prefill & Decode Mixed on `64× H200`) | Option B: Uncached Stop-and-Copy PD Disaggregation (`512 GB/s` Full KV Transfer After Layer 80) | Option C (Recommended): **`SGLang / vLLM v1` + `NVIDIA Dynamo (NIXL) / Mooncake` (`84%` Global Radix Prefix Hit + Layer-Pipelined `GPUDirect RDMA` · `8P + 16D = 24× H200`)** |
| :--- | :--- | :--- | :--- |
| **Target Scenario** | Short prompts (`<1K` tokens) without strict `P99 ITL` SLAs | Early PD prototypes lacking global prefix deduplication or layer-pipelined RDMA | **Enterprise `16K`-context RAG, multi-turn agents, and coding assistants (`800 QPS` · `16,384` input + `512` output tokens)** |
| **Cross-Node KV Transfer Bandwidth** | `0` (colocated, but `16K` prefills stall active decode streams on the same GPU) | **`512.0 GB/s (4,096 Gbps)`** (`2.56 GB`/req × `200` prefills/s saturates 11× `400GbE` NICs!) | **`17.9 GB/s (143 Gbps, `-96.5%` reduction!)** (`84%` global prefix cache hit + `FP8/MLA` delta-only transfer) |
| **Exposed KV Transfer Latency** | N/A (`P99 ITL` degrades to `28.4 ms` due to prefill interference) | **`+290.0 ms`** (waits for all 80 layers to finish before copying `2.56 GB`) | **`+0.4 ms` (`-99.9%` reduction! Layer $L$ KV is DMA-pushed via `GPUDirect RDMA` while Layer $L+1$ computes)** |
| **`P99 TTFT` & `P99 ITL` (`Goodput`)** | `TTFT = 640 ms` · **`ITL = 28.4 ms` (`68.5%` SLA Goodput)** | `TTFT = 475 ms` · `ITL = 12.2 ms` | **`P99 TTFT = 175 ms` (`3.66×` faster) · `P99 ITL = 11.8 ms` (`99.6%` SLA Goodput)** |
| **GPU Fleet & 3-Year Total TCO** | **`64× H200`** (throttled to `B=14` to limit ITL spikes) · **`$5.04M` 3-Yr TCO** | **`48× H200`** · **`$3.78M` 3-Yr TCO** | **`24× H200` (`8×H200 Prefill + 16×H200 Decode`, `-62.5%` GPUs) · `$1.89M` 3-Yr TCO (`$3.15M` saved)** |

> **Architect's Takeaway**: Colocating compute-bound **Prefill** (`>250` FLOPs/Byte) and memory-bandwidth-bound **Decode** (`1–36` FLOPs/Byte) on the same GPUs forces a painful trade-off: either `16K` prompts spike `P99 ITL` to `28.4ms`, or concurrency must be throttled down to `B=14` (requiring **`64× H200`**). Yet naive PD disaggregation on `Llama-70B` (`160 KB/tok` FP8 KV = `2.56 GB` per `16K` request) generates a **`512 GB/s` cross-node KV flood** at `200` prefills/s. By deploying **`SGLang / vLLM v1` with `NVIDIA Dynamo (NIXL)` or `Mooncake`**: **(1) Global RadixTree Prefix Caching (`84%` hit rate)** + `FP8/MLA` compression cuts cross-node KV traffic by **`-96.5%` (`512 → 17.9 GB/s`)** so only the `16%` uncached suffix crosses the wire, and **(2) Layer-Pipelined `GPUDirect RDMA`** overlaps `98%` of KV DMA writes behind layer-by-layer prefill execution (`0.4ms` exposed handoff), shrinking the fleet by **`-62.5%` (`64 → 24× H200` in an `8P:16D` split)** and saving **`$3.15M` over 3 years**.

---

## 2. Exact KV Bandwidth & `xP:yD` Ratio Formulas

1. **Per-Token KV Footprint ($b_{\text{KV}}$)**:
   - `Llama-3.3-70B (GQA-8, 80 layers)`: **`320 KB/tok` (BF16)** or **`160 KB/tok` (FP8)** $\rightarrow$ `2.56 GB` per `16K` prompt.
   - `DeepSeek-V3/R1-671B (MLA, 61 layers, compressed dim 576)`: **`34.3 KB/tok` (FP8)** $\rightarrow$ `0.55 GB` per `16K` prompt (`4.66×` smaller).
2. **Optimal Prefill-to-Decode GPU Ratio ($N_P / N_D$)**:
   $$\frac{N_P}{N_D} = \frac{L_{\text{in,uncached}}}{L_{\text{out}}} \times \frac{C_{\text{Decode}}}{C_{\text{Prefill}}} \approx 0.072 \times \frac{L_{\text{in}}(1 - h_{\text{prefix}})}{L_{\text{out}}}$$
   For `16K` input (`84%` prefix hit $\rightarrow$ `2,620` uncached tokens) and `512` output tokens, $N_P / N_D \approx 1:2$ (**`8× H200 Prefill + 16× H200 Decode`**).

---

## 3. Engine Selection Matrix & Pre-Production Checklist

| Engine / Framework | Primary Strength | Best Enterprise Workload Fit |
| :--- | :--- | :--- |
| **`vLLM v1`** | Broadest Day-0 model support, zero-overhead multiprocessing scheduler, multi-LoRA | Multi-model enterprise MaaS & multimodal endpoints |
| **`SGLang`** | Native `RadixAttention` tree cache, fastest `XGrammar` JSON engine, `DeepEP` MoE | Multi-turn Agents, structured outputs, `DeepSeek-671B` PD split |
| **`TensorRT-LLM`** | Peak `Blackwell B200/GB200 NVFP4` kernel efficiency & C++ runtime | Ultra-high-QPS flagship services & `NVL72` SuperPods |
| **`NVIDIA Dynamo` / `Mooncake`** | Global KV directory, `HBM ⇄ DDR5 ⇄ NVMe` pool, layer-pipelined `NIXL` RDMA | Mandatory orchestration & KV transport fabric for PD disaggregation |

- **Pre-Production Checklist**:
  - [ ] Verify `nvidia-peermem` is loaded so KV blocks transfer via zero-copy `GPUDirect RDMA` (`IB / RoCEv2`), never over TCP sockets.
  - [ ] Enable layer-wise asynchronous KV push so Layer $L$ DMA runs concurrently with Layer $L+1$ GEMM/Attention.
  - [ ] Enable elastic P/D role switching in `Dynamo` to absorb sudden long-document prefill bursts without static queue starvation.
