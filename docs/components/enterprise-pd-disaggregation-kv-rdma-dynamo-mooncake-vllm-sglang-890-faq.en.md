# Enterprise LLM Prefill-Decode (PD) Disaggregation Architecture, Cross-Node KV Cache GPUDirect RDMA Bandwidth Math & 4-Stack (`NVIDIA Dynamo / Mooncake / SGLang / vLLM V1`) Selection Guide (`#890`)

> 🌐 **Language**: **[简体中文 (`enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq.md`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#505`)**: **[Open PD Disaggregation, KV RDMA Math & 4-Stack Selection H5 Lab](../h5/pd-disaggregation-kv-rdma-dynamo-mooncake-890-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-sizer.html](../reports/enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-cards.html](../reports/enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-cards.html)**
> 🔗 **Related Deep Dives**: [InfiniBand vs. RoCEv2 Selection](ib-vs-ethernet-roce-selection-faq.en.md) · [TP/PP/DP/EP Parallelism & Speculative Decoding](enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-sizer-faq.en.md) · [3-Watermark GPU Sizer & PTU Math](enterprise-gpu-capacity-sizer-three-watermarks-tpm-tps-ptu-littles-law-faq.en.md)

![Enterprise PD Disaggregation, KV RDMA Bandwidth & 4-Stack Selection Summary](../../assets/svg/enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq-summary.svg)

---

## 📌 Executive Summary (3-Minute Takeaways)

When designing enterprise LLM serving platforms for long-context RAG, multi-turn agents, and reasoning models, deciding between **Colocated Continuous Batching + Chunked Prefill** and **Prefill-Decode (PD) Disaggregation** directly determines **P99 Inter-Token Latency (ITL), SLA-compliant Goodput, and total GPU count**:

1. **Why Colocated Serving Stalls Under Long Inputs**: Prefill is strictly **Compute-Bound** (arithmetic intensity $>250\text{ FLOPs/Byte}$), saturating GPU Tensor Cores for `180–320 ms` on a single `16K` prompt. Decode is strictly **Memory-Bandwidth-Bound** ($\approx 1\text{–}32\text{ FLOPs/Byte}$), requiring `<15 ms` HBM sweeps per token. Co-locating both stages causes periodic Prefill chunk interference and HBM KV capacity contention, driving `P99 ITL` to `58.4 ms` and dropping dual-SLA `Goodput` to `61.2%`.
2. **Quantitative Crossover Boundary**:
   - **Stay on Colocated + Chunked Prefill**: Clusters with **`≤ 8–16 GPUs`**, short prompts (**$S_{\text{in}} \le 2\text{K}$**), or **no `100G–400G RDMA` fabric**.
   - **Adopt PD Disaggregation**: Clusters with **`≥ 16 GPUs`**, long contexts (**$S_{\text{in}} \ge 4\text{K–}16\text{K}$**), strict streaming SLOs (**$\text{P99 ITL} \le 15\text{–}20\text{ ms}$**), and **`100G–400G RoCEv2 / InfiniBand GPUDirect RDMA`**.
3. **Production Benchmark Impact (`600 QPS @ 16K In / 512 Out`)**: Deploying **`12P + 4 Flex + 16D = 32× H200` Elastic PD Disaggregation + `84%` Global Radix Prefix Cache + `DeepSeek MLA FP8` (`4.66×` smaller KV) + Layer-wise Pipelined `GPUDirect RDMA Write` (`99.8%` overlap, `0.42 ms` exposed)** slashes **`P99 ITL` `4.79×` (`58.4 → 12.2 ms`)**, lifts **`Goodput` from `61.2%` to `99.6%`**, and shrinks the fleet from `88× H200` to **`32× H200` (`-63.6%` GPUs, saving `$4.03M` over 3 years)**.

| Core Decision Metric (`600 QPS` · `16K In / 512 Out` · `SLA: TTFT ≤ 500ms, ITL ≤ 18ms`) | ⛔ Option A: Colocated + Chunked Prefill (`GQA-8 FP8`) | ⚠️ Option B: Static `1P:1D` + Blocking Whole-KV Copy | ✅ Option C (Recommended): Elastic `Flex-PD (12P+4Flex+16D)` + `MLA FP8` + Layer-wise `NIXL/Mooncake RDMA` | Key Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Time to First Token (`P99 TTFT`)** | `1,480.0 ms` | `460.0 ms` | **`315.0 ms` (`84%` prefix hit + layer-wise pipeline)** | **`4.70×` faster first token** |
| **Inter-Token Latency (`P99 ITL`)** | `58.4 ms` (Prefill chunk interference) | `15.8 ms` | **`12.2 ms` (Decode pool gets 100% of `4.8 TB/s` HBM3e)** | **`4.79×` smoother streaming** |
| **Cross-Node KV RDMA Bandwidth** | `0 GB/s` (intra-node contention) | `786.4 GB/s` (full uncached KV copy) | **`54.0 GB/s` (`84%` delta transfer + `MLA FP8`, `13.5%` line rate)** | **`-93.1%` network traffic** |
| **Dual-SLA Compliant `Goodput`** | `61.2%` | `89.4%` (diurnal ratio mismatch & OOM drops) | **`99.6%` (`2.2s` role flip + `85%` Decode KV lease gate)** | **`+38.4 pts` Goodput, `0.0%` drops** |
| **Fleet Size & 3-Year Total TCO** | `88× H200` (**`$6.34M`**) | `56× H200` (`$4.03M`) | **`32× H200` (`$2.30M`, `$0.024 / 1M` goodput tokens)** | **Saves `56× H200` (`-63.6%` / `-$4.03M`)** |

---

## Q1: Why Do Prefill and Decode Clash on the Same GPU?

| Dimension | Prefill Stage (Prompt Processing) | Decode Stage (Autoregressive Token Generation) | Colocated Interference Mechanism |
| :--- | :--- | :--- | :--- |
| **Compute Pattern** | Matrix-Matrix (**GEMM**) across thousands of tokens | Matrix-Vector (**GEMV**), `1` token per sequence per step | Prefill demands large token chunks; Decode demands sub-15ms step cadence |
| **Arithmetic Intensity** | **$250\text{–}1,000+\text{ FLOPs/Byte}$** (Compute-Bound) | **$1\text{–}32\text{ FLOPs/Byte}$** (HBM Bandwidth-Bound) | Even a `2,048`-token Prefill chunk injects `+25–45 ms` spikes into Decode ITL |
| **Optimal Parallelism** | Intra-node **`TP=8` + Sequence Parallelism (`USP`)** | Low **`TP=2/4`** or MoE **`Attention-DP × Expert-EP`** | Colocated instances force a single suboptimal parallelism topology |
| **Optimal Hardware SKU** | Compute-dense **`H100 80GB` / `B200`** | Bandwidth & capacity-dense **`H200 141GB` / `MI325X 256GB`** | Colocated pools overpay for uniform high-memory SKUs across all nodes |

---

## Q2: Hand-Calculating Per-Token KV Size and Cross-Node RDMA Bandwidth

### 1. Per-Token KV Cache Footprint (`MHA` vs. `GQA-8` vs. `DeepSeek MLA` in `FP8`)

$$\text{KV}_{\text{bytes/tok}} = 2 \times L \times H_{kv} \times d_h \times b_{\text{kv}}, \qquad \text{KV}_{\text{MLA, bytes/tok}} = L \times (d_c + d_r) \times b_{\text{kv}}$$

- **Standard MHA (`80L, H_kv=64, d_h=128, FP8`)**: $2 \times 80 \times 64 \times 128 \times 1 = \mathbf{1,310.72\text{ KB/tok}}$ (`21.47 GB` per `16K` request).
- **Standard GQA-8 (`80L, H_kv=8, d_h=128, FP8`)**: $2 \times 80 \times 8 \times 128 \times 1 = \mathbf{163.84\text{ KB/tok}}$ (`2.684 GB` per `16K` request).
- **DeepSeek MLA (`61L, d_c=512, d_r=64, FP8`)**: $61 \times 576 \times 1 = \mathbf{35.14\text{ KB/tok}}$ (`0.576 GB` per `16K` request — **`4.66×` smaller than GQA-8**).

### 2. Cluster-Wide Cross-Node KV RDMA Bandwidth ($BW_{\text{KV}}$)

With a global Prefix Cache hit rate $r_{\text{hit}} = 84\%$ at `600 QPS` and $S_{\text{in}} = 16,384$:

$$BW_{\text{KV}} = \text{QPS} \times S_{\text{in}} \times (1 - r_{\text{hit}}) \times \text{KV}_{\text{bytes/tok}} = 600 \times 16,384 \times 0.16 \times 35.14\text{ KB} = \mathbf{55.27\text{ GB/s}}$$

Spread across `12` Prefill GPUs, each GPU transmits only **`4.61 GB/s`** — under `10%` of a single `400GbE RoCEv2` NIC (`50 GB/s` line rate). And with **layer-wise asynchronous `GPUDirect RDMA Write`**, layers $1 \dots L-1$ overlap 100% with forward compute, leaving only layer $L$ (**`0.42 ms`**) exposed on the critical path.

---

## Q3: 4-Stack Architecture Matrix (`NVIDIA Dynamo` vs. `Mooncake` vs. `SGLang` vs. `vLLM V1`)

| Dimension | **NVIDIA Dynamo (`NIXL`)** | **Mooncake (`Transfer Engine`)** | **SGLang (`Disaggregated PD`)** | **vLLM V1 (`NixlConnector / LMCache`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Transfer Transport** | `NIXL` (NVLink, IBGDA, RoCEv2, GDS) | `Mooncake Transfer Engine` (multi-NIC RDMA + DRAM pool) | Native `Mooncake` / `NIXL` non-blocking layer-wise push | Modular `KVConnector` (`NixlConnector` / `LMCache`) |
| **Dynamic P:D Auto-Scaling** | **Built-in `Dynamo Planner`** (SLA-driven role scaling) | **Built-in `Conductor`** (KVCache-centric scheduling) | **`SGLang Router`** (cache-aware consistent routing) | **K8s `Gateway API Inference Extension (GIE)`** |
| **Best Fit Scenario** | Multi-node NVIDIA `H100/H200/B200` enterprise clouds | `128K–1M` long-context RAG & multi-TB distributed DRAM KV pools | `DeepSeek 671B` / `Qwen3 MoE` (`Attention-DP × EP` + `RadixAttention`) | Standardized multi-model Kubernetes platforms & heterogeneous GPUs |

---

## ✅ Production Readiness Checklist

- [ ] **Verify GPUDirect RDMA Line Rate**: Confirm `ib_write_bw` achieves `≥ 45 GB/s` per `400G` NIC with BIOS **`PCIe ACS = Disabled`** (`nvidia-smi topo -m` shows `PIX`, never `SYS`);
- [ ] **Enable Layer-Wise Asynchronous KV Transfer**: Overlap KV transmission for layers $1 \dots L-1$ with forward computation so exposed handoff latency stays `< 0.5 ms`;
- [ ] **Enforce `85%` Decode KV Pre-Admission Leases**: Acquire Decode HBM page leases before Prefill execution to guarantee `0.0%` handoff OOM drops;
- [ ] **Provision `15%–25%` Flex Dual-Role Nodes**: Support `2.2s` weight-resident role switching between daytime `16K RAG` (`3P:1D`) and nighttime `4K CoT` (`1P:3D`).
