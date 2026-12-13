# Enterprise `Prefill-Decode (PD) Disaggregation` vs. `Colocated Chunked Prefill` Boundary, Cross-Node KV Cache RDMA Bandwidth Sizer & Four-Stack (`NVIDIA Dynamo` / `Mooncake` / `vLLM V1` / `SGLang`) Selection Guide (`#911`)

> 🌐 **Language**: **[简体中文 (`enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-faq.md`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#526`)**: **[Open PD Disaggregation Boundary, KV RDMA Bandwidth Sizer & Dynamo/Mooncake Interactive H5 Lab](../h5/pd-disaggregation-kv-rdma-dynamo-mooncake-911-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-sizer.html](../reports/enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-cards.html](../reports/enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-cards.html)**
> 🔗 **Related Deep Dives**: [PD Disaggregation & KV Offload (`pd-disaggregation-kv-offload-selection-faq.en.md`)](pd-disaggregation-kv-offload-selection-faq.en.md) · [Heterogeneous GPU PD (`#842`)](enterprise-heterogeneous-gpu-pd-disaggregation-h100-b200-prefill-h200-decode-sizer-faq.en.md) · [H5 Academy Chapter 04](../h5-academy/04-pd-disaggregation.html)

![Enterprise PD Disaggregation vs Colocated Chunked Prefill & KV RDMA Sizer Summary](../../assets/svg/enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Colocated Serving Fails Under Long-Context Concurrency**:
   - **Prefill is Compute-Bound** (`Arithmetic Intensity > 250 FLOPs/Byte`, saturating Tensor Cores), whereas **Decode is Memory-Bandwidth-Bound** (`Arithmetic Intensity = 1–32 FLOPs/Byte`, bottlenecked on reading full model weights and KV Cache from HBM every single token).
   - Mixing both on the same GPU causes every incoming `16K` RAG prompt to stall in-flight Decode batches from `11.5 ms` to **`132.0 ms` (`P99 ITL`)**, collapsing SLA-compliant **Goodput to `42.5%`**. Even with **`Chunked Prefill (chunk_size=2048)`**, piggybacked Prefill chunks still stretch `P99 ITL` to **`38.5 ms` (`2.1×` over a strict `18 ms` streaming SLO)**.
2. **Clear Architectural Boundary (When to Colocate vs. When to Disaggregate)**:
   - **Choose `Colocated + Chunked Prefill`**: When total fleet size is **`<= 16 GPUs`**, average prompt length is short (`< 2,048 tokens`), the cluster lacks RDMA (`25G/100G TCP` only), or workloads are asynchronous batch jobs.
   - **Choose `PD Disaggregation`**: When fleet size is **`>= 16 GPUs`**, inputs are medium-to-long (`>= 4,096 tokens`), `100G–400G RoCEv2 / InfiniBand RDMA` is available, and interactive applications require strict **`P99 ITL <= 15–18 ms`**.
3. **30-Second KV Cache RDMA Bandwidth Formula & 3-Year TCO Impact (`400 QPS @ 16K in / 512 out, Llama-3.3-70B FP8`)**:
   - $\text{KV}_{\text{transfer}} = S_{\text{in}} \times \text{BytesPerToken} \times (1 - r_{\text{hit}})$. With **`75%` Prefix Cache hit rate** via `NVIDIA Dynamo / Mooncake` KV-aware routing, per-request KV transfer drops from `2.62 GB` to **`0.655 GB`**, taking just **`14.6 ms`** over `400GbE GPUDirect RDMA Write` (`21.8 GB/s` per Prefill NIC, `48.5%` port utilization).
   - Cuts **`P99 ITL` `11.19×` (`132.0 ms → 11.8 ms`)**, lifts **Goodput from `42.5%` to `99.6%`**, and shrinks the required fleet from `80× H200` (`$5.76M`) to **`12P + 20D = 32 GPUs` (`$2.30M`, saving `48 GPUs / -60.0%` and `$3.46M` over 3 years)**.

| Core Metric (`400 QPS @ 16K in / 512 out` · `70B FP8`) | ⛔ Colocated Continuous Batching | ⚠️ Colocated + Chunked Prefill (`2048`) | ✅ **`12P + 20D PD Disaggregation` + `Dynamo/Mooncake RDMA`** | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **P99 Inter-Token Latency (`P99 ITL`, SLO `<= 18ms`)** | `132.0 ms` | `38.5 ms` | **`11.8 ms` (`4.8 TB/s` HBM dedicated to Decode)** | **`11.19×` lower tail jitter** |
| **P99 Time to First Token (`P99 TTFT`, SLO `<= 800ms`)** | `1,480.0 ms` | `620.0 ms` | **`340.0 ms` (incl. `14.6 ms` RDMA KV transfer)** | **`4.35×` faster first token** |
| **SLA-Compliant Goodput (`%`)** | `42.5%` | `76.4%` | **`99.6%` (`+57.1 pts`)** | **Eliminates SLA over-provisioning** |
| **Cross-Node KV Transfer / Per-NIC Load** | `0 GB` | `0 GB` | **`0.655 GB/req` (`75%` prefix hit) · `21.8 GB/s/NIC`** | **Fits comfortably inside single `400G RoCEv2`** |
| **Required Fleet & 3-Year TCO** | `80× H200` (`$5.76M`) | `56× H200` (`$4.03M`) | **`32 GPUs` (`12P + 20D`, `$2.30M`)** | **Saves `48 GPUs (-60.0%)` & `$3.46M`** |

---

## ⚖️ 2. Open-Source PD Disaggregation Stack Selection Matrix

| Dimension | **NVIDIA Dynamo (`NIXL`)** | **Mooncake (`KVCache-Centric`)** | **SGLang (`PD + RadixAttention`)** | **vLLM V1 (`Disaggregated Connector`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Core Architecture** | Full-stack distributed inference control plane + **NIXL** unified non-blocking memory/network transfer layer | Distributed **Pinned DRAM + RDMA KV Cache Pool** decoupling Prefill and Decode | Native **Radix tree prefix router** + layer-wise Mooncake/NIXL RDMA KV transfer | Broadest model coverage with pluggable `KVConnector` (`NIXL`, `Mooncake`, `LMCache`) |
| **Best Enterprise Fit** | **Multi-node H100/H200/B200/NVL72 clusters needing dynamic P:D scaling & heterogeneous TP reshaping** | **Ultra-long context (`32K–1M`) & multi-turn RAG needing TB-scale shared DRAM KV pools** | **DeepSeek 671B MoE (`MLA + DeepEP`) & high-prefix-reuse agentic workloads** | **Standardized multi-model K8s MaaS platforms across heterogeneous accelerators** |

---

## ✅ 3. Pre-Production Checklist

- [ ] **Enforce the 16-GPU & RDMA threshold**: Use `Colocated + Chunked Prefill` when `<= 16 GPUs` or without `100G+ RDMA`; switch to `PD Disaggregation` for `>= 16 GPUs` and `Input >= 4K`;
- [ ] **Enable Layer-Wise Pipelined KV Transfer** over GPUDirect RDMA Write so layer $l$ KV transfers overlap with layer $l+1$ Prefill computation;
- [ ] **Pair PD Disaggregation with KV-Aware Prefix Routing** (`>= 70%` prefix hit rate) to cut cross-node RDMA traffic by `3×–5×`;
- [ ] **Assign `20%–25%` Flex dual-role nodes** to absorb daytime RAG (`3P:5D`) vs. nighttime Reasoning CoT (`1P:4D`) shifts without reloading model weights.
