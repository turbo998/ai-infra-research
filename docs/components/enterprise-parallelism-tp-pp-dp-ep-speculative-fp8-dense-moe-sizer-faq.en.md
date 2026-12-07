# Enterprise Parallelism (`TP` / `PP` / `DP` / `EP`) & Inference Acceleration (`MTP` / `EAGLE-3`, `Radix Prefix Cache`, `FP8` / `NVFP4`) Sizer for Dense (`70B`/`405B`) & Sparse MoE (`DeepSeek 671B`) (#838)

> **Executive Summary (3-Minute Read)**: Deploying **`800 QPS` of enterprise LLM traffic across Dense (`70B/405B`) and Sparse MoE (`DeepSeek-V3/R1 671B`) models** using **naive cross-node Tensor Parallelism (`TP=16` BF16) and unthrottled speculative decoding** causes severe performance collapse: `TP=16` triggers **`2L = 122` synchronous cross-node `All-Reduce` barriers per generated token** (adding `+18.6ms/tok` in network latency alone and pushing `P99 TPOT` to `34.2ms`), duplicates `MLA` KV Cache across TP ranks, and slices routed experts into narrow tiles that starve Tensor Cores (`1,480 tok/s/GPU`), requiring **`112× H200` GPUs (`$8.06M` 3-year TCO)**. By adopting a **Topology-Aware Parallelism & Conditional Acceleration Blueprint**—(1) **Locking Dense `TP` Strictly Inside Intra-Node NVLink** (`70B FP8` at `TP=4×DP=2`; `405B FP8` at single-node `8× H200 TP=8` with zero cross-node TP), (2) **Decoupling MoE into `Attention-DP=32 × Expert-EP=32` with `DeepEP` Pure-IBGDA & Dual-Microbatch Ping-Pong Overlap** (hiding `96%` of `All-to-All` latency and eliminating KV duplication), and (3) **Adaptive `MTP / EAGLE-3` Speculative Decoding Gated at Batch Breakeven $B_{\text{crit}} = 36$** (`2.18×` faster `6.4ms` TPOT at $B \le 36$, auto-bypassed at $B > 36$ to prevent compute roofline saturation) + **`Block-Scaled FP8` + `86%` Prefix Caching**—enterprises multiply per-GPU throughput **`3.11×` (`1,480 → 4,610 tok/s/H200`)**, hold high-load `P99 TPOT` at **`11.8ms`**, and shrink the fleet from `112× H200` to **`36× H200` (`-67.9%`, saving `$5.47M` over 3 years)**.

![Enterprise Parallelism TP/PP/DP/EP & Acceleration Sizer for Dense & MoE](../../assets/svg/enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-sizer-faq-summary.svg)

---

## 1. Executive Summary Card: Parallelism & Acceleration Trade-Off Matrix

| Strategy / Accelerator | Communication Primitive (Per Layer) | Primary Metric Improved | Overhead & Red-Line Boundary | Optimal Recipe (Dense vs. MoE) |
| :--- | :--- | :--- | :--- | :--- |
| **Tensor Parallelism (`TP`)** | `2× All-Reduce` per layer | **Lowers single-stream `TTFT` & `TPOT`** via aggregated HBM bandwidth | Latency-bound; cross-node RDMA TP adds `+18.6ms/tok` stall | **Lock strictly inside intra-node NVLink (`TP≤8`) or `NVL72`** |
| **Pipeline Parallelism (`PP`)** | `1× P2P Send/Recv` at stage boundaries | **Fits models exceeding single-node HBM** with tiny cross-node traffic | Pipeline bubbles; **does not reduce single-stream `TPOT`** | Fallback only when fitting `405B/671B` across `80GB H100` nodes |
| **Attention Data Parallelism (`Attention-DP`)** | **Zero intra-layer communication** | **Scales QPS linearly** & eliminates `MLA` KV duplication across ranks | Requires `All-to-All` dispatch before entering shared MoE experts | **Mandatory for `DeepSeek 671B` Decode (`Attention-DP=32`)** |
| **Expert Parallelism (`EP` + `DeepEP`)** | `2× All-to-All` (Dispatch + Combine) | **Preserves full expert GEMM tile dimensions** on Tensor Cores | Expert load skew & cross-node `All-to-All` latency | Pair **`DeepEP IBGDA` two-batch ping-pong overlap + `EPLB` load balancing** |
| **Speculative Decoding (`MTP` / `EAGLE-3`)** | Draft head shares target hidden states | **Cuts `TPOT` by `2.18×` (`6.4ms`) at low/medium batch (`B ≤ 36`)** | Multiplies verification FLOPs by $(K+1)$; **degrades throughput at `B > 36`** | **Enable dynamically at `B ≤ 36`; auto-bypass (`K=0`) at `B > 36`** |
| **Quantization (`Block FP8` / `NVFP4`)** | Halves collective & KV payload bytes | **Doubles Tensor Core TFLOPS & halves HBM weight/KV traffic** | `W4A16 AWQ` incurs dequantization overhead at large batch sizes | **Use native `Block-Scaled FP8` (`H200`) or `NVFP4` (`B200`) for high QPS** |

---

## 2. Companion Interactive Tools & Reproducible Model

- 📱 **Interactive H5 Learning Lab**: [`docs/h5/parallelism-tp-pp-dp-ep-speculative-fp8-sizer-lab.html`](../h5/parallelism-tp-pp-dp-ep-speculative-fp8-sizer-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-sizer.html`](../reports/enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-sizer-cards.html`](../reports/enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_parallelism_tp_pp_dp_ep_speculative_fp8_dense_moe_sizer/run.py`](../../experiments/enterprise_parallelism_tp_pp_dp_ep_speculative_fp8_dense_moe_sizer/run.py)
