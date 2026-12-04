# Enterprise Edge-Cloud Hybrid AI & On-Device NPU/SLM Offload Architecture & Sizing Guide: `100% Cloud LLM` vs. `100% Pure Edge SLM` vs. `65% On-Device 45-TOPS NPU (3B/7B-INT4) + 35% Data-Center 24×H200 Router`

> **Language / 语言**: [简体中文](./enterprise-edge-cloud-hybrid-npu-slm-offload-router-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/edge-cloud-hybrid-npu-slm-offload-router-lab.html) · [🧮 HTML Interactive Sizer](../reports/enterprise-edge-cloud-hybrid-npu-slm-offload-router-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-edge-cloud-hybrid-npu-slm-offload-router-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_edge_cloud_hybrid_npu_slm_offload_router_sizer/README.md)

![Enterprise Edge-Cloud Hybrid AI & On-Device NPU Offload Summary](../../assets/svg/enterprise-edge-cloud-hybrid-npu-slm-offload-router-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Read)

| Dimension | Option A: `100%` Cloud LLM (`64× H200` Data Center or `$6.48M` Cloud API) | Option B: `100%` Pure On-Device SLM (`3B/7B-INT4` on `45-TOPS` NPU) | Option C (Recommended): **`65%` On-Device NPU (`3B/7B-INT4` @ `$0` Cloud Cost) + `35%` Confidence-Gated Escalation to `24× H200` (`671B/70B`)** |
| :--- | :--- | :--- | :--- |
| **Target Scenario** | Thin clients without local accelerators on wired LAN | Simple offline voice commands | **Enterprise `50,000`-seat AI PC fleet, automotive cockpits, retail POS, and field tablets (`600 QPS` aggregate peak · `18B` tokens/day)** |
| **Weighted `P99 TTFT` & Offline Survival** | `245 ms` (`0%` availability in cellular dead zones) | **`45 ms` (`100%` offline availability)** | **`118 ms` weighted (`45ms` for `65%` local tasks + `100%` offline survival for core workflows)** |
| **Composite Enterprise Task Accuracy** | `95.4%` | **`68.4%`** (fails complex multi-system policy reasoning) | **`95.1%` (`+26.7 pts` over pure edge; within `0.3 pts` of 100% cloud frontier)** |
| **Data-Center GPU Fleet & 3-Yr TCO** | **`64× H200` (`$5.04M`)** or **`$6.48M` Cloud API** | `0` data-center GPUs | **`24× H200` (`-62.5%` data-center GPUs) · `$1.89M` 3-Yr TCO (`$3.15M–$4.59M / -70.8%` saved)** |

> **Architect's Takeaway**: Across `50,000` enterprise AI PCs, vehicles, or field tablets equipped with `45-TOPS` NPUs, routing `100%` of routine drafting, local summarization, and device control to the cloud wastes **`64× H200` (`$5.04M`)** and breaks whenever connectivity drops. By deploying a **`3B/7B-INT4` SLM (`2.1–4.2 GB` RAM via `ONNX Runtime GenAI / llama.cpp / MLX`) on the endpoint NPU** to handle **`65%` of local requests in `45ms TTFT` at `$0` cloud cost**, and escalating only **`35%` of low-confidence ($\Delta p < 0.35$) or cross-system ERP queries** (after on-device PII scrubbing and `1,600 → 350`-token context compression) to a **`24× H200` data-center cluster**, enterprises retain **`95.1%` accuracy**, cut data-center GPUs by **`-62.5%`**, and save **`$3.15M–$4.59M` over 3 years**.

---

## 2. Quantitative Edge NPU & Data-Center Sizing Math (`50,000` Endpoints · `600 QPS`)

1. **On-Device NPU Bandwidth & Memory Footprint**:
   A `3B-INT4` model occupies `1.65 GB` weights + `0.45 GB` KV/runtime = **`2.1 GB` RAM**. On `LPDDR5x-8533` (`136 GB/s` at `65%` efficiency), local decode runs at $136 \times 0.65 / 2.1 = \mathbf{42.1\text{ tok/s}}$ (`23.7ms ITL`, `45ms TTFT`) within a `5W` NPU power envelope.
2. **Data-Center Fleet Reduction (`64 → 24× H200`)**:
   Offloading `65%` (`390 QPS`) to endpoint NPUs and compressing the remaining `35%` (`210 QPS`) prompts by `-55%` on-device shrinks data-center compute demand from `64× H200` to **`24× H200` (`-62.5%`)**.

---

## 3. Pre-Production Checklist

- [ ] Standardize on `ONNX Runtime GenAI` or `llama.cpp` with pluggable hardware Execution Providers (`QNN`, `OpenVINO`, `DirectML`, `CoreML`) across Windows, macOS, and embedded Linux.
- [ ] Run on-device PII scrubbing and context compression before transmitting any escalated prompt over cellular/WAN links.
- [ ] Enforce a `300ms` WAN RTT timeout that gracefully falls back to the local on-device SLM in poor-connectivity zones.
