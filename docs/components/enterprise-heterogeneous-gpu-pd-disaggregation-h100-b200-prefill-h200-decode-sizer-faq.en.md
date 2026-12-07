# Enterprise Heterogeneous GPU PD Disaggregation (`Compute-Dense H100 / B200 Prefill` × `Bandwidth-Dense H200 141GB / MI325X Decode`) & Cross-SKU NIXL KV Sizer (#842)

> **Executive Summary (3-Minute Read)**: Procuring a homogeneous **`80× H200` colocated cluster (`$5.76M` 3-year TCO)** to serve **`700 QPS` of long-context enterprise traffic (`16,384` input tokens, `512` output tokens)** wastes massive CapEx: because **`H100 (80GB)` and `H200 (141GB)` share the exact same FP8 Tensor Core compute (`1,979 TFLOPS`)**, running compute-bound Prefill on `H200` delivers **`0%` TTFT speedup** while leaving **`71.6%` of its expensive `141GB HBM3e` idle**. Conversely, memory-bandwidth-bound Decode desperately needs `H200` (`4.8 TB/s`, `141GB`) or `MI325X` (`6.0 TB/s`, `256GB`) to hold thousands of concurrent `Little's Law` KV streams at low `ITL`. By architecting a **Heterogeneous GPU PD-Disaggregated Pool**—pairing **`16× H100 80GB` (or `8× B200`) as a Compute-Dense Prefill Pool** with **`16× H200 141GB` as a Bandwidth/Capacity-Dense Decode Pool** linked via `NVIDIA Dynamo NIXL / Mooncake` zero-copy cross-TP RDMA (`0.48ms` exposed handoff)—enterprises slash new `H200` procurement by **`-80.0%` (`80 → 16× H200`)**, achieve **`240ms` P99 TTFT and `11.8ms` P99 ITL (`99.6%` Goodput)**, and cut 3-year TCO by **`-61.1%` (`$5.76M → $2.24M`, saving `$3.52M`)**.

![Enterprise Heterogeneous GPU PD Disaggregation H100/B200 Prefill x H200 Decode Sizer](../../assets/svg/enterprise-heterogeneous-gpu-pd-disaggregation-h100-b200-prefill-h200-decode-sizer-faq-summary.svg)

---

## 1. Executive Summary Card: Homogeneous vs. Heterogeneous GPU PD Pairing

| Dimension | ⛔ Homogeneous `80× H200` Colocated | ⚠️ Homogeneous `32× H200` PD Split | ✅ Heterogeneous `16× H100 (P) + 16× H200 (D)` (Target) | Architectural Gain & Principle |
| :--- | :--- | :--- | :--- | :--- |
| **Prefill Hardware Efficiency** | `71.6%` of `141GB HBM3e` sits unused during Prefill | Overpays for `141GB` HBM3e on 16 Prefill GPUs | **`16× H100 80GB` delivers identical `1,979 TFLOPS` at lower CapEx** | Match Prefill by `min($ / FP8_TFLOPS)` |
| **Decode Hardware Efficiency** | Contended by Prefill chunks (`52.0ms` P99 ITL) | `16× H200` (`4.8 TB/s`) | **`16× H200 141GB` dedicated 100% to HBM-bound Decode** | Match Decode by `min($ / HBM_TB_per_sec)` |
| **Tail Latency (`P99 TTFT / ITL`)** | `1,180 ms` / `52.0 ms` | `240 ms` / `11.8 ms` | **`P99 TTFT = 240 ms` · `P99 ITL = 11.8 ms` (`99.6%` Goodput)** | `0.48ms` cross-TP NIXL RDMA scatter-gather |
| **Fleet & 3-Year TCO** | **`80× H200` (`$5.76M`)** | `32× H200` (`$2.30M`) | **`16× H100 + 16× H200 = 32 GPUs` (`$2.24M` / `$1.82M` with reused H100s)** | **`-$3.52M` saved (`-61.1%` TCO, `-80%` H200s)** |

---

## 2. Companion Interactive Tools & Reproducible Model

- 📱 **457th Interactive H5 Learning Lab**: [`docs/h5/heterogeneous-gpu-pd-h100-b200-h200-sizer-lab.html`](../h5/heterogeneous-gpu-pd-h100-b200-h200-sizer-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-heterogeneous-gpu-pd-disaggregation-h100-b200-prefill-h200-decode-sizer.html`](../reports/enterprise-heterogeneous-gpu-pd-disaggregation-h100-b200-prefill-h200-decode-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-heterogeneous-gpu-pd-disaggregation-h100-b200-prefill-h200-decode-sizer-cards.html`](../reports/enterprise-heterogeneous-gpu-pd-disaggregation-h100-b200-prefill-h200-decode-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_heterogeneous_gpu_pd_disaggregation_h100_b200_prefill_h200_decode_sizer/run.py`](../../experiments/enterprise_heterogeneous_gpu_pd_disaggregation_h100_b200_prefill_h200_decode_sizer/run.py)
