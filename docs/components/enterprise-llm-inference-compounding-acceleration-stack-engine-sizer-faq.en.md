# [Milestone `#680 🏆`] Enterprise LLM Inference 5-Layer Compounding Acceleration Stack (`PD Disaggregation` × `Distributed KV Pool` × `EAGLE-3/MTP Speculative Decoding` × `5D Parallelism` × `FP8/NVFP4`), Interference Matrix, Engine Selection (`SGLang` vs. `vLLM v1` vs. `TensorRT-LLM` vs. `NVIDIA Dynamo`) & `TPM / PTU / GPU` Fleet Sizer

> **Language / 语言**: [简体中文](./enterprise-llm-inference-compounding-acceleration-stack-engine-sizer-faq.md) | **English**  
> **Interactive Study & Sandboxes**: [📱 Interactive H5 Study Lab](../h5/llm-inference-compounding-acceleration-stack-engine-sizer-lab.html) · [🧮 Interactive HTML Sizer](../reports/enterprise-llm-inference-compounding-acceleration-stack-engine-sizer.html) · [🃏 7-Card 4:5 Visual Benchmark Deck](../reports/enterprise-llm-inference-compounding-acceleration-stack-engine-sizer-cards.html) · [🔬 Reproducible Python Model (`#680`)](../../experiments/enterprise_llm_inference_compounding_acceleration_stack_engine_sizer/README.md)

![#680 Milestone Overview: 5-Layer Compounding Stack, Interference Matrix & Engine Sizer](../../assets/svg/enterprise-llm-inference-compounding-acceleration-stack-engine-faq-summary.svg)

---

## 1. 3-Minute Executive Takeaways

After mastering individual optimization layers (`#669` Ultra-Long-Context `USP`, `#676` Multi-LoRA Serving, `#677` Distributed KV Pool `LMCache/Mooncake`, `#678` `EAGLE-3/MTP` Speculative Decoding, and `#679` `671B` Sparse MoE `Wide-EP + DeepEP + EPLB`), Enterprise **Cloud & AI Solution Architects** face the ultimate integration question during architecture review boards:
> **"If `FP8 Quantization` yields `1.65×`, `PD Disaggregation` yields `1.48×`, `Distributed KV Pool` yields `2.15×`, `Speculative Decoding` yields `2.68×`, and `Asymmetric TP/Wide-EP` yields `1.62×`, why doesn't enabling all 5 layers multiply cluster throughput by `22.79×` — and why does blindly turning on all knobs at once (`Static γ=5 Draft + W4A16 INT4 + Blocking EP`) actually degrade `P99 TPOT` from `24.8 ms` to `27.6 ms`?"**

| Architecture Option (`300 QPS` Enterprise RAG + Agentic Reasoning, `16,384` Input / `1,024` Output Tokens, SLA: `P99 TTFT ≤ 500 ms`, `P99 TPOT ≤ 18.0 ms`) | Provisioned Fleet (`PTUs` / `H200`) | KV Reuse % / Speculative $\Omega$ | `P99 TTFT` / `P99 TPOT` | Single-Stream Speed (`1/TPOT`) | SLA Goodput % | Annual Total Cost (`Annual TCO`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Arch A: Cloud Managed Provisioned Throughput (`PTU`)**<br>`368.64M Weighted TPM` (`1× Input + 4× Output` weight) | **`980 PTUs`** | `52.0%` / `1.00` | `640.0 ms` ✕ / `21.5 ms` ✕ | `46.5 tok/s` | `78.4%` | **`$2,940,000 / yr`**<br>(`$0.303 / 1M Out Tok`) |
| **Arch B: Naive Co-Located Monolithic Baseline (`vLLM`)**<br>`TP=8` Co-located, no cross-node KV pool, no `PD`, no `MTP` | **`160× H200`** | `24.5%` / `1.00` | `1,840.0 ms` ✕ / `24.8 ms` ✕ | `40.3 tok/s` | `48.2%` | **`$2,663,040 / yr`**<br>(`$0.275 / 1M Out Tok`) |
| **Arch C: Over-Stacked Anti-Pattern (`All-Knobs-On`)**<br>Co-located + Static $\gamma=5$ Draft + `W4A16 INT4` + Blocking `EP` | **`96× H200`** | `62.0%` / `1.54` | `790.0 ms` ✕ / **`27.6 ms` ✕ (Worse!)** | `36.2 tok/s` | `61.5%` | **`$1,597,824 / yr`**<br>(`$0.165 / 1M Out Tok`) |
| **★ Arch D: Roofline-Coupled 5-Layer Golden Stack**<br>`NVIDIA Dynamo + Mooncake PD` + `L2 400G RDMA KV Pool (88.5%)` + `Asym P(TP=4)/D(TP=2)` + `Batch-Gated MTP (γ=2, Ω=2.24)` + `Native FP8` | **`44× H200`**<br>(`12P + 32D`) | **`88.5%` / `2.24`** | **`285.0 ms` ✓ / `13.8 ms` ✓** | **`72.5 tok/s`** | **`99.6%` ✓** | **`$732,336 / yr`**<br>(**`-72.5%` GPUs, `-$2.21M/yr` vs PTU**) |

---

## 2. Deep-Dive Q&A: End-to-End `QPS → TPM / TPS / PTU / GPU` Conversion & Roofline Coupling Laws

### Q1: How do we accurately convert business `QPS` and token lengths into `Single-Stream TPS`, `Cluster Total TPS`, `Input/Output TPM`, Cloud `PTUs`, and self-hosted `GPU` counts?

A frequent architectural error is conflating **Single-Stream User Generation Speed ($\text{TPS}_{\text{user}} = 1/\text{TPOT}$)** with **Cluster Aggregate Throughput ($\text{TPS}_{\text{cluster}}$)**. For an enterprise workload at `300 QPS`, average input $L_{\text{in}} = 16,384\text{ tokens}$, average output $L_{\text{out}} = 1,024\text{ tokens}$, with SLA targets `P99 TTFT ≤ 500 ms` and `P99 TPOT ≤ 18.0 ms`, follow this 4-step hand-calculation:

1. **Single-Stream User Generation Rate ($\text{TPS}_{\text{user}}$) — Governed by HBM Bandwidth & Step Latency**:
   $$\text{TPS}_{\text{user}} = \frac{1,000\text{ ms/s}}{\text{TPOT (ms)}} \implies \text{For }\text{TPOT} \le 18.0\text{ ms, each stream must sustain }\ge \mathbf{55.6\text{ tokens/s/user}}$$
   > ⚠️ **Architectural Rule**: Adding more horizontal GPU replicas **never** improves single-stream $\text{TPS}_{\text{user}}$. Achieving `13.8 ms` P99 TPOT (`72.5 tok/s/user`) requires **decoupling Prefill interference (`PD Disaggregation`) + halving weight bytes (`Native FP8`) + minimizing communication radius (`TP=2` or `DeepEP LL`) + multiplying tokens generated per weight read (`MTP Ω = 2.24`)**.

2. **Cluster Aggregate Throughput ($\text{TPS}_{\text{cluster}}$ & $\text{TPM}$)**:
   $$\text{TPS}_{\text{in,cluster}} = \text{QPS} \times L_{\text{in}} = 300 \times 16,384 = \mathbf{4,915,200\text{ input tok/s}} \implies \text{TPM}_{\text{in}} = 4.9152\text{M} \times 60 = \mathbf{294.91\text{M Input TPM}}$$
   $$\text{TPS}_{\text{out,cluster}} = \text{QPS} \times L_{\text{out}} = 300 \times 1,024 = \mathbf{307,200\text{ output tok/s}} \implies \text{TPM}_{\text{out}} = 0.3072\text{M} \times 60 = \mathbf{18.43\text{M Output TPM}}$$
   $$\text{TPM}_{\text{total,unweighted}} = 294.91\text{M} + 18.43\text{M} = \mathbf{313.34\text{M Total Unweighted TPM}}$$

3. **Cloud Provisioned Throughput Unit (`PTU`) Conversion (`4×` Output Token Weighting)**:
   Because each output token requires a full autoregressive memory-bound pass, cloud providers weight output tokens at **`4×` (or `3×–5×`)** input tokens when metering PTU capacity:
   $$\text{TPM}_{\text{weighted}} = \text{TPM}_{\text{in}} + 4.0 \times \text{TPM}_{\text{out}} = 294.91\text{M} + 4 \times 18.432\text{M} = \mathbf{368.64\text{M Weighted PTU TPM}}$$
   At `376,163 Weighted TPM / PTU` and `$3,000 / PTU / year`:
   $$N_{\text{PTU}} = \left\lceil \frac{368,640,000}{376,163} \right\rceil = \mathbf{980\text{ PTUs}} \implies \text{Annual Cloud PTU Cost} = \mathbf{\$2,940,000 / \text{yr}}$$

4. **Little's Law In-Flight Concurrency ($C_{\text{active}}$) & Shared KV Cache Pool Sizing**:
   Under **Arch D** (`TTFT = 0.285 s`, decode duration $T_{\text{decode}} = 1,024 \times 0.0138\text{ s} = 14.131\text{ s}$):
   $$C_{\text{active}} = \lambda \times W = 300\text{ req/s} \times (0.285 + 14.131)\text{ s} = \mathbf{4,325\text{ concurrent active sessions}}$$
   With `88.5%` prefix and `CacheBlend` RAG chunk deduplication across the `L1 HBM + L2 400G RDMA Host DDR5` pool, `32` Decode `H200` GPUs (`16× TP=2` replicas) comfortably hold the active working set while `12` Prefill `H200` GPUs (`3× TP=4` replicas) process the `11.5%` uncached delta tokens.

---

### Q2: Why don't isolated speedups multiply linearly (`22.79×` myth), and how does the `5×5` Coupling Matrix ($\eta_{i,j}$) separate Constructive Synergy from Destructive Interference?

Every LLM optimization contends for three physical ceilings: **① HBM Bandwidth (`3.74 TB/s` effective on `H200`)**, **② TensorCore Compute Roofline (`1,150 TFLOPS FP8`, ridge point $I_{\text{ridge}} = 307.5\text{ tokens/pass}$)**, and **③ Inter-Node RDMA Bandwidth/Latency (`43.2 GB/s/NIC`, `8.2 µs` `IBGDA`)**:

| Optimization Pair (`Layer i` $\times$ `Layer j`) | Coupling $\eta_{i,j}$ | Regime | Physical Mechanism & Measured Production Impact | SA Design Rule |
| :--- | :--- | :--- | :--- | :--- |
| **`PD Disaggregation` $\times$ `L2 400G RDMA KV Pool` (`LMCache / Mooncake`)** | **`1.34×`** | **✅ Constructive Synergy** | Shared `400G GPUDirect RDMA / NIXL` zero-copy fabric handles both cross-instance L2 KV retrieval (`88.5%` hit, `12.1 ms` exposed) and `P→D` KV handoff, slashing Prefill GPU count by **`3.6×`** | Always co-design `PD Disaggregation` with an RDMA-backed L2 Host DRAM KV store |
| **`PD Disaggregation` $\times$ `Asymmetric Parallelism` (`P: TP=4/EP=16` vs `D: TP=2/EP=32`)** | **`1.28×`** | **✅ Constructive Synergy** | Eliminates `+14.2 ms` chunked-prefill decode jitter; Prefill runs compute-optimal (`64.8%` MFU) while Decode runs bandwidth-optimal | Never force identical `TP/EP` degrees onto disaggregated Prefill and Decode pools |
| **`Native FP8 / NVFP4` $\times$ `Batch-Gated MTP ($\gamma=2$)`** | **`1.19×`** | **✅ Constructive Synergy** | `FP8` doubles the `H200` verification ridge point to **`307.5 tok/pass`**, keeping $B \times (\gamma+1) = 32 \times 3 = 96$ strictly bandwidth-bound for a **`2.24×`** net step speedup | Pair speculative decoding strictly with hardware-native `FP8` (Hopper) or `NVFP4` (Blackwell) |
| **⛔ `Static Draft ($\gamma=5$)` $\times$ `High-Batch / Wide-EP All-to-All`** | **`0.58×`** | **⛔ Destructive Interference** | At $B=48$, $\gamma=5$ inflates verified tokens to $M_v=288$ (hitting the `307.5` compute wall) and multiplies `DeepEP LL` `All-to-All` bytes `6×` (`8.2 µs → 29.4 µs`), degrading **Arch C** `P99 TPOT` to **`27.6 ms`** | Cap speculation at **Native `MTP (γ=1–2)`** with a **dynamic batch controller ($\gamma=0$ when $B>48$)** |
| **⛔ `W4A16 INT4 Weight-Only` $\times$ `High-Batch Decode / Long Prefill`** | **`0.81×`** | **⛔ Destructive Interference** | On-the-fly `INT4 → FP16` register dequantization adds **`+21%`** TensorCore execution stall once $M_v > 128$, making `W4A16` slower than `W8A8 FP8` | Use native `W8A8 FP8` rather than `W4A16 INT4` on Hopper/Blackwell production fleets |
| **⛔ `Unmerged Multi-LoRA (S-LoRA)` $\times$ `SpecDecode / 256-Expert MoE`** | **`0.64×`** | **⛔ Destructive Interference** | Gathering heterogeneous LoRA ranks across `256` experts or `5` draft steps fragments `BGMV` kernels (`+38%` launch overhead) | Isolate `500+` Multi-LoRA on dedicated Dense `8B–70B` pools; merge LoRA for tenants `> 18.5 QPS` |

---

### Q3: How should architects select between `vLLM v1`, `SGLang`, `TensorRT-LLM`, and `NVIDIA Dynamo + Mooncake`?

| Evaluation Dimension | `vLLM v1` (`APC + Chunked Prefill + Punica`) | `SGLang` (`RadixAttention + DeepEP + Native MTP`) | `TensorRT-LLM` (`C++ Executor + FP8/NVFP4`) | `NVIDIA Dynamo + Mooncake Store` (Control Plane + `SGLang/vLLM` Workers) |
| :--- | :--- | :--- | :--- | :--- |
| **Core Architectural Strength** | Broadest Day-0 model support & industry-standard `S-LoRA/Punica` multi-adapter paging | **`RadixAttention` prefix tree + native `DeepEP HT/LL` dual-batch overlap + zero-overhead scheduler** | Lowest single-stream C++ graph latency & peak Blackwell `NVFP4` / Hopper `FP8` kernels | **Cluster-wide KV-aware routing + `NIXL 400G RDMA` zero-copy KV pool + elastic P:D autoscaling** |
| **Dense `70B-FP8` Throughput / GPU** | `615 tok/s/GPU` | `690 tok/s/GPU` | **`735 tok/s/GPU`** | **`748 tok/s/GPU`** (with global prefix affinity & `PD`) |
| **Sparse MoE `671B-FP8` Throughput / GPU** | `310 tok/s/GPU` | **`585 tok/s/GPU`** (`DeepEP + EPLB + MTP`) | `560 tok/s/GPU` | **`640 tok/s/GPU`** (`Mooncake` L2 KV pool + `SGLang` `Wide-EP` workers) |
| **Agent / RAG KV Cache Reuse %** | `74.0%` (Block-hash APC) | `86.5%` (Radix tree matching) | `72.0%` | **`91.4%`** (Cross-instance L2 RDMA + `CacheBlend` non-prefix reuse) |
| **Multi-LoRA Density** | **★ `500+` active adapters/node** | Up to `64` adapters | Up to `128` pre-built ranks | **★ Hybrid routing (`vLLM` pool for LoRA, `SGLang` pool for MoE/Agent)** |
| **Primary Enterprise Fit** | General Dense `8B–70B` serving & `500`-tenant Multi-LoRA SaaS platforms | **`DeepSeek-V3/R1 671B`, `Qwen3-MoE`, multi-step Agent trees, structured JSON generation** | Ultra-low `P99 TPOT (< 8 ms)` fixed-model tier on `GB200 NVL72` / `H200` | **Production clusters (`≥ 32 GPUs`) running long-context RAG & Agentic reasoning** |

---

## 3. Pre-Production Verification Checklist

- [ ] **1. Enforce the 4-Metric Capacity Standard**: Document **① Single-Stream $\text{TPS}_{\text{user}} = 1000/\text{TPOT}_{\text{SLA}}$**, **② Cluster $\text{TPM}_{\text{in}} / \text{TPM}_{\text{out}}$**, **③ `4×` Weighted Cloud `PTU` benchmark**, and **④ Little's Law active KV concurrency**.
- [ ] **2. Run the Roofline Coupling Audit before Stacking Features**: Never combine static $\gamma \ge 4$ external draft models with `Wide-EP` or high-batch decode; enforce **Native `MTP (γ=1–2)` + Dynamic $\gamma(B)$ Gating** and **Native `W8A8 FP8 / NVFP4`**.
- [ ] **3. Unify `PD Disaggregation` and `L2 KV Offloading` on `400G GPUDirect RDMA` (`NIXL / Mooncake`)**: Verify cross-node KV fetch sustains $\ge 35\text{ GB/s}$ ($< 15\text{ ms}$ exposed latency) and $\ge 85\%$ prefix/RAG hit rate.
- [ ] **4. Deploy Heterogeneous Worker Pools under `NVIDIA Dynamo`**: Route `671B MoE` and tree-structured Agent workloads to `SGLang` workers and high-density `S-LoRA` workloads to `vLLM v1` workers.
