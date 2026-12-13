# Enterprise LLM Quantization Selection (`BF16` vs. `128×128 Block-Scaled FP8` vs. `W4A16 AWQ` vs. `Blackwell NVFP4`) & `Batch=24` Dequantization Crossover Sizer (`#938`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-quantization-bf16-fp8-w4a16-nvfp4-crossover-938-faq.md`)](enterprise-quantization-bf16-fp8-w4a16-nvfp4-crossover-938-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#553`)**: **[Open BF16 vs. Block-FP8 vs. W4A16 vs. NVFP4 & Batch=24 Dequantization Crossover H5 Lab](../h5/quantization-bf16-fp8-w4a16-nvfp4-crossover-938-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-quantization-bf16-fp8-w4a16-nvfp4-crossover-938-sizer.html](../reports/enterprise-quantization-bf16-fp8-w4a16-nvfp4-crossover-938-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-quantization-bf16-fp8-w4a16-nvfp4-crossover-938-cards.html](../reports/enterprise-quantization-bf16-fp8-w4a16-nvfp4-crossover-938-cards.html)**
> 🔗 **Related H5 Academy**: [03 GPU Sizing](../h5-academy/03-gpu-sizing.html?lang=en) · [05 Parallelism & Quantization](../h5-academy/05-parallelism-acceleration.html?lang=en)

![Enterprise Quantization Selection & Batch=24 Crossover Sizer Summary](../../assets/svg/enterprise-quantization-bf16-fp8-w4a16-nvfp4-crossover-938-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **The `Batch = 24` Dequantization Crossover (`Why W8A8 FP8 Beats W4A16 AWQ by +31.6% at High Concurrency`)**:
   - While `W4A16 AWQ` halves weight memory traffic at `Batch ≤ 24`, it must dequantize `INT4` weights back to `FP16` in registers and execute on **`16-bit Tensor Cores` (`989 TFLOPS` on H200)**;
   - Above **`Batch = 24`** (and during all `Prefill` passes), native **`W8A8 128×128 Block-Scaled FP8`** executes directly on **`8-bit Tensor Cores` (`1,979 TFLOPS`, `2×` compute, zero dequantization overhead)** — delivering **`+31.6%` higher per-GPU throughput (`1,880 vs. 1,420 tok/s/GPU`)** while preserving **`99.8%` accuracy** and fitting full `DeepSeek 671B` (`671 GB`) inside a single `8× H200` node (`1,128 GB`).
2. **Next-Gen `Blackwell NVFP4` (`W4A4` Dual-Scale Micro-Blocks, `9,000 TFLOPS`)**:
   - Pairing `16`-element `E2M1` micro-blocks (`FP8 E4M3` local scale + `FP32` tensor scale) with native `4-bit Tensor Cores` (`9,000 TFLOPS`) retains **`99.4%` accuracy** and shrinks a `900 QPS` `671B` fleet from `128× H200 BF16 ($9.22M)` to **`48× H200 Block-FP8 ($3.46M, -$5.76M)`** or **`24× B200 NVFP4 ($2.74M, saving -$6.48M / -70.3%)`**.

| Quantization Format (`900 QPS @ 671B MoE`) | Bitwidth | Tensor Core Peak | `671B` Weight VRAM | Accuracy Retained | High-Batch (`B=64`) Throughput | Fleet & 3-Yr TCO |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`BF16` (H200 Baseline)** | `W16A16` | `989 TFLOPS` | `1,342 GB` (2 nodes) | `100.0%` | `720 tok/s/GPU` | `128× H200` (`$9.22M`) |
| **`W4A16 AWQ` (Weight-Only)** | `W4A16` | `989 TFLOPS` (FP16 TC) | `336 GB` | `98.2%` | `1,420 tok/s/GPU` | `64× H200` (`$4.61M`) |
| **✅ `128×128 Block-FP8` (H200)** | **`W8A8`** | **`1,979 TFLOPS` (8-bit TC)** | **`671 GB` (1 node!)** | **`99.8%`** | **`1,880 tok/s/GPU` (`+32%`)** | **`48× H200` (`$3.46M`, `-$5.76M`)** |
| **🚀 `Blackwell NVFP4` (B200)** | **`W4A4`** | **`9,000 TFLOPS` (4-bit TC)** | **`336 GB`** | **`99.4%`** | **`3,850 tok/s/GPU`** | **`24× B200` (`$2.74M`, `-$6.48M`)** |

---

## ✅ 2. Pre-Production Checklist

- [ ] Use **`128×128 Block-Scaled W8A8 FP8`** for all Hopper (`H100/H200/L40S`) and `MI300X/MI325X` production pools operating at `Batch > 24`;
- [ ] Restrict `W4A16 AWQ` (with `Marlin` kernels) to memory-constrained single-GPU/low-batch (`B ≤ 24`) edge deployments;
- [ ] Adopt native **`NVFP4` / `MXFP4`** on `Blackwell B200/GB200` and `AMD MI355X` after calibration verification.
