# Enterprise Model Quantization (`BF16` vs. `Block-Scaled FP8` vs. `W4A16 AWQ` vs. `Blackwell NVFP4`), Dequantization Batch Crossover & KV Calibration Sizer (#844)

> **Executive Summary (3-Minute Read)**: Serving **`900 QPS` of enterprise `DeepSeek-V3/R1 671B MoE` or `Llama-3.3-70B` traffic** in **unquantized `BF16` (`1,342 GB` weights requiring a 2-node split and running at half Tensor Core TFLOPS)** demands **`128× H200` GPUs (`$9.22M` 3-year TCO)**. Conversely, applying **`W4A16 AWQ` weight-only quantization to high-concurrency production pools (`Batch > 24`)** backfires because INT4 weights must be dequantized on-the-fly to `BF16` and executed on 16-bit Tensor Cores (`989 TFLOPS`), making `W4A16` **`24%` slower than native `W8A8 FP8` (`1,979 TFLOPS`) at production batch sizes**. By standardizing on **Hardware-Native Block-Scaled Quantization**—(1) **`128×128 Block-Scaled W8A8 FP8 + Calibrated FP8 E4M3 KV Cache` on Hopper `H100/H200`** (fitting `671B` inside a single `1,128GB` `8×H200` NVLink node at **`99.8%` accuracy retention** and lifting throughput `2.66×` to **`4,580 tok/s/H200`** on **`48× H200` = `$3.46M`, saving `$5.76M / -62.5%`**), or (2) **`16-Element Micro-Scaled NVFP4` on Blackwell `B200`** (`336 GB` weights, `9,000 TFLOPS`, **`99.4%` accuracy retention** on **`24× B200` = `$2.74M`, saving `$6.48M / -70.3%`**)—enterprises maximize both accuracy and token economics.

![Enterprise Model Quantization BF16 vs Block-FP8 vs W4A16 AWQ vs Blackwell NVFP4 Sizer](../../assets/svg/enterprise-quantization-bf16-fp8-w4a16-nvfp4-kv-calibration-tco-sizer-faq-summary.svg)

---

## 1. Executive Summary Card: 4-Precision Production Matrix (`900 QPS` · `671B MoE`)

| Precision Format | Weight / KV Footprint (`671B`) | Tensor Core Engine | Accuracy Retention | Optimal Batch & Hardware Regime | Fleet & 3-Yr TCO |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **⛔ Unquantized `BF16` (`W16A16`)** | `1,342 GB` (2-node split) | 16-bit (`989 TFLOPS`) | `100.0%` | Baseline reference only | **`128× H200` (`$9.22M`)** |
| **⚖️ Weight-Only `W4A16 AWQ`** | `336 GB` + BF16/FP8 KV | 16-bit (`989 TFLOPS` + dequant) | `98.6%` | **Low concurrency (`B ≤ 24`), `A100`, or single `48GB L40S` (`70B`)** | `64× H200` (`$4.61M`) |
| **✅ `Block-Scaled FP8` (`W8A8`)** | **`671 GB` (Single `8×H200` node!)** | **Native FP8 (`1,979 TFLOPS`)** | **`99.8%`** | **High-QPS production (`B > 24`) on `H100 / H200 / MI300X`** | **`48× H200` (`$3.46M`, `-$5.76M`)** |
| **🚀 Blackwell `NVFP4` (`W4A4`)** | **`336 GB` (`16`-elem micro-blocks)** | **Native FP4 (`9,000 TFLOPS`)** | **`99.4%`** | **Next-gen `Blackwell B200 / GB200 NVL72` fleets** | **`24× B200` (`$2.74M`, `-$6.48M`)** |

---

## 2. Companion Interactive Tools & Reproducible Model

- 📱 **459th Interactive H5 Learning Lab**: [`docs/h5/quantization-bf16-fp8-w4a16-nvfp4-tco-sizer-lab.html`](../h5/quantization-bf16-fp8-w4a16-nvfp4-tco-sizer-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-quantization-bf16-fp8-w4a16-nvfp4-kv-calibration-tco-sizer.html`](../reports/enterprise-quantization-bf16-fp8-w4a16-nvfp4-kv-calibration-tco-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-quantization-bf16-fp8-w4a16-nvfp4-kv-calibration-tco-sizer-cards.html`](../reports/enterprise-quantization-bf16-fp8-w4a16-nvfp4-kv-calibration-tco-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_quantization_bf16_fp8_w4a16_nvfp4_kv_calibration_tco_sizer/run.py`](../../experiments/enterprise_quantization_bf16_fp8_w4a16_nvfp4_kv_calibration_tco_sizer/run.py)
