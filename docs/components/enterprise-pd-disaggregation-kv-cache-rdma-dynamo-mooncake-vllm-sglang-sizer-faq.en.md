# Enterprise PD Disaggregation vs. Colocated Chunked Prefill Boundary, Cross-Node KV Cache RDMA Bandwidth Sizer & 4-Stack Comparison (`NVIDIA Dynamo` / `Mooncake` / `vLLM V1` / `SGLang`) (#837)

> **Executive Summary (3-Minute Read)**: Serving **`600 QPS` of long-context enterprise RAG and multi-turn Agent traffic (`16,384` input tokens, `512` output tokens)** on a traditional **Colocated Continuous Batching + Chunked Prefill pool** creates a fundamental hardware conflict: compute-bound Prefill chunks saturate Tensor Cores and stall memory-bandwidth-bound Decode steps sitting in the same batch, spiking **`P99 Inter-Token Latency (ITL)` to `64.5 ms`** (breaching the `<14.5ms` streaming SLA), collapsing **SLA-compliant Goodput to `31.4%`**, and forcing **`88× H200` GPUs (`$6.34M` 3-year TCO)** to keep per-node concurrency artificially low. By architecting a **3-Layer Elastic PD-Disaggregated Serving Fabric**—(1) **Physical `12P + 4Flex + 16D` Pool Isolation** (`12× H200` compute-dense Prefill + `16× H200` bandwidth-dense Decode + `4× H200` zero-restart Flex workers that flip roles in `50ms` between daytime RAG and nighttime CoT), (2) **Global `84.0%` Radix Prefix Caching + `MLA FP8` Delta KV Transfer** (slashing cross-node KV RDMA traffic by **`-96.3%` from `1,500 GB/s` to `55.3 GB/s`**), and (3) **Layer-Pipelined `GPUDirect RDMA Write` (`NVIDIA Dynamo NIXL / Mooncake / SGLang`)** that hides `99.84%` of KV transfer inside Prefill layer computation (`285ms → 0.45ms` exposed handoff)—enterprises cut `P99 ITL` to **`12.4 ms` (`5.20×` faster)**, `P99 TTFT` to **`265 ms`**, lift SLA Goodput **`3.17×` to `99.5%`**, and shrink the fleet from `88× H200` to **`32× H200` (`-63.6%`, saving `$4.03M` over 3 years)**.

![Enterprise PD Disaggregation vs Colocated Chunked Prefill, KV RDMA Sizer & Stack Comparison](../../assets/svg/enterprise-pd-disaggregation-kv-cache-rdma-dynamo-mooncake-vllm-sglang-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (Architect's Quick-Glance Matrix)

| Dimension | ⛔ Colocated + Chunked Prefill (Baseline) | ⚠️ Naive Stop-and-Copy Full-KV PD Split | ✅ Elastic `12P+4Flex+16D` + 84% Prefix + Layer-Pipelined RDMA (Target) | Architectural Gain & Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **Prefill / Decode Interference** | 16K Prefill chunks stall co-resident Decode | Isolated pools, but blocking KV copy stalls TTFT | **Zero interference + `0.45ms` exposed layer-pipelined RDMA handoff** | Eliminates streaming token stutter |
| **Streaming Tail (`P99 ITL`)** | `64.5 ms` (severe SLA breach) | `13.2 ms` | **`12.4 ms` (`5.20×` faster, strictly `<14.5ms` SLA)** | Decode pool runs pure HBM-bound batches |
| **First-Token Tail (`P99 TTFT`)** | `1,420 ms` | `540 ms` (`+285ms` stop-and-copy stall) | **`265 ms` (`5.36×` faster via `84%` Prefix Cache + async RDMA)** | Layer $l$ transfers while Layer $l+1$ computes |
| **Cross-Node KV RDMA Traffic** | `0 GB/s` (intra-GPU) | `1,500.0 GB/s` (uncached GQA-8 flood) | **`55.3 GB/s` (`-96.3%` via `16%` uncached delta + `MLA FP8`)** | Easily fits within `400G RoCEv2 / IB` rails |
| **SLA Goodput & 3-Yr TCO** | `31.4%` · **`88× H200` (`$6.34M`)** | `88.2%` · `48× H200` (`$3.46M`) | **`99.5% Goodput` · `32× H200` (`12P+4Flex+16D`, `$2.30M`)** | **`-$4.03M` saved (`-63.6%` GPUs)** |

---

## 2. Four-Stack Architecture Comparison (`Dynamo` vs. `Mooncake` vs. `SGLang` vs. `vLLM V1`)

| Stack | Core Transport & KV Engine | Best Fit Scenario for Solution Architects |
| :--- | :--- | :--- |
| **NVIDIA Dynamo (`NIXL`)** | Unified `NIXL` non-blocking zero-copy transport across NVLink/MNNVL, IBGDA, RoCEv2, and GDS + dynamic `xPyD` Planner | **Homogeneous/Heterogeneous NVIDIA fleets (`H100/H200/B200/GB200 NVL72`) needing automated P:D scaling** |
| **Mooncake** | Centralized distributed KV Cache pool over multi-NIC RDMA striping (pooling host DDR5 + HBM across nodes) | **Long-context (`32K–1M`) multi-turn RAG/Agents with massive shared prefix working sets** |
| **SGLang** | Native `RadixAttention` prefix tree + layer-pipelined `Mooncake/NIXL` PD + `DeepEP` two-batch ping-pong overlap | **DeepSeek-V3/R1 `671B MoE` and latency-critical multi-turn Agent production clusters** |
| **vLLM V1 (`LMCache`)** | Modular `KVConnector` API integrating `LMCache` and `NIXL` with broad 100+ model & multi-vendor GPU support | **Standardized enterprise Kubernetes MaaS platforms serving diverse dense & multimodal models** |

---

## 3. Companion Interactive Tools & Reproducible Model

- 📱 **Interactive H5 Learning Lab**: [`docs/h5/pd-disaggregation-kv-rdma-dynamo-mooncake-lab.html`](../h5/pd-disaggregation-kv-rdma-dynamo-mooncake-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-pd-disaggregation-kv-cache-rdma-dynamo-mooncake-vllm-sglang-sizer.html`](../reports/enterprise-pd-disaggregation-kv-cache-rdma-dynamo-mooncake-vllm-sglang-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-pd-disaggregation-kv-cache-rdma-dynamo-mooncake-vllm-sglang-sizer-cards.html`](../reports/enterprise-pd-disaggregation-kv-cache-rdma-dynamo-mooncake-vllm-sglang-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_pd_disaggregation_kv_cache_rdma_dynamo_mooncake_vllm_sglang_sizer/run.py`](../../experiments/enterprise_pd_disaggregation_kv_cache_rdma_dynamo_mooncake_vllm_sglang_sizer/run.py)
