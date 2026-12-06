# Enterprise Model Quantization Precision & Hardware Sizer Guide: `BF16/FP16` vs. `Block-Scaled W8A8 FP8` vs. `W4A16 AWQ/Marlin` vs. `Blackwell Native W4A4 NVFP4` (#797)

> **Language / 语言**: [简体中文](./enterprise-llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_llm_quantization_bf16_fp8_w4a16_awq_nvfp4_accuracy_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise Model Quantization BF16 vs Block-Scaled FP8 vs W4A16 AWQ vs Blackwell NVFP4 Sizer Summary](../../assets/svg/enterprise-llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | Option A: Full Precision `BF16 / FP16` (`W16A16`) | Option B: Weight-Only `W4A16 AWQ` (`Marlin` Kernel · 4-bit Weights, 16-bit Activations) | Option C: Hopper `Block-Scaled W8A8 FP8` (`128×128` Weight Blocks + `FP8 KV`) ✅ | Option D: Blackwell Native `W4A4 NVFP4` (`16-elem` Micro-Blocks + Sensitive-Layer `FP8`) 🚀 |
|---|---|---|---|---|
| **Target Enterprise Workload** | Serving `70B Dense / 671B MoE` at `1,200 QPS` (`4,096 in / 512 out`, coding/math accuracy retention `≥ 99.0%`) | Memory-constrained edge or low-concurrency interactive pools (`Batch B ≤ 16`) | High-concurrency Hopper (`H100/H200`) production pools (`Batch B = 32..128`) | Next-gen Blackwell (`B200 / GB200`) clusters targeting maximum token density |
| **Weight Footprint (`70B` / `671B`)** | `140 GB` / `1,342 GB` (`671B` OOMs on a single `8× H200` `1,128GB` node) | **`35 GB` / `336 GB`** (`4×` compression) | **`70 GB` / `671 GB`** (fits `671B` on `1× 8-GPU H200` node with `457 GB` free for KV Cache) | **`35 GB` / `376 GB`** (including `FP8 E4M3` per-16 micro-scales) |
| **Hardware Tensor Core Peak** | `989 TFLOPS` (H200 BF16) | **Capped at `989 TFLOPS` (`FP16` Tensor Core)** + register dequantization overhead | **`1,979 TFLOPS` (H200 FP8 Tensor Core · `2.0×` compute)** | **`4,500 TFLOPS` (B200) / `5,000 TFLOPS` (GB200 NVFP4 · `4.55×` vs. H200 BF16)** |
| **Low-Batch (`B=8`) vs. High-Batch (`B=96`) Decode `ITL`** | `B=8`: `18.6 ms`<br/>`B=96`: `28.4 ms` | **`B=8`: `5.6 ms` (`1.75×` faster than FP8)**<br/>**`B=96`: `24.8 ms` ❌ (`-42.7%` slower than FP8!)** | `B=8`: `9.8 ms`<br/>**`B=96`: `14.2 ms` ✅ (Hopper High-Batch Winner)** | **`B=8`: `3.8 ms`**<br/>**`B=96`: `6.4 ms` ✅ (Wins across all batch sizes)** |
| **Coding/Math Accuracy Retention (`LiveCodeBench / AIME`)** | `100.0%` | `97.6%` (`-2.4%` drop on long CoT math) | **`99.8%` ✅** (fine-grained `128×128` block scaling) | **`99.4%` ✅** (`16`-element micro-scaling + first/last 2 layers & router in `FP8/BF16`) |
| **Fleet Required for `1,200 QPS` & 3-Yr TCO** | **`128× H200` (`$10.08M`)** | **`88× H200` (`$6.93M`)** | **`64× H200` (`$5.04M` · Saves `$5.04M / -50.0%`)** | **`16× B200` (`$1.82M` · Saves `$8.26M / -81.9%`)** |

---

## 2. Core Architectural Deep Dive: The `B_cross = 28` `W4A16` vs. `W8A8 FP8` Roofline Crossover & `NVFP4` Micro-Scaling

### Q1: Why does `W4A16 AWQ` beat `W8A8 FP8` at `B=8` (`5.6ms` vs. `9.8ms`) yet lose badly at `B=96` (`24.8ms` vs. `14.2ms`)?
- **`W4A16` has no native `4-bit × 16-bit` Tensor Core instruction**: Weights are fetched from HBM as `4-bit` integers, unpacked/dequantized to `FP16` inside registers, and executed on **`FP16 Tensor Cores` (`989 TFLOPS`)**.
- At **low batch sizes ($B \le 16$, memory-bandwidth bound)**, cutting HBM weight reads in half makes `W4A16` `1.75×` faster than `FP8`.
- Above the **critical batch crossover ($B_{\text{cross}} = 28$) and during all long-prompt Prefills**, execution becomes **compute-bound**: `W8A8 FP8` runs natively on **`1,979 TFLOPS` FP8 Tensor Cores** with zero register dequantization overhead, beating `W4A16` by **`1.75×` at $B=96$ (`14.2ms` vs. `24.8ms`)** and **`1.79×` on Prefill TTFT (`148ms` vs. `265ms`)**.

### Q2: How does Blackwell `W4A4 NVFP4` achieve both `4,500 TFLOPS` speed and `99.4%` accuracy retention?
Blackwell's 5th-Gen Tensor Cores execute native `4-bit × 4-bit` (`E2M1`) matrix multiplication (`4,500 TFLOPS` on B200) using **hardware two-level micro-block scaling (`1` `FP8 E4M3` scale factor per `16` contiguous values + `1` `FP32` tensor scale)**. Keeping the MoE router gate in `FP32` and the first/last 2 transformer layers in `FP8` preserves **`99.4%` coding/math accuracy** while cutting the `1,200 QPS` fleet to **`16× B200` (`$1.82M`, `-81.9%` vs. `BF16`)**.

---

## 3. Quantitative Decision Matrix (`1,200 QPS` · `70B/671B` Production Fleet)

| Metric | Option A: `BF16` (`H200`) | Option B: `W4A16 AWQ` (`H200`) | Option C: **`Block-Scaled W8A8 FP8` (`H200`)** ✅ | Option D: **`Native W4A4 NVFP4` (`B200`)** 🚀 |
|---|---|---|---|---|
| **Bytes/Param & `671B` Weight HBM** | `2.0 B` (`1,342 GB`) | `0.5 B` (`336 GB`) | **`1.0 B` (`671 GB`)** | **`0.56 B` (`376 GB` w/ micro-scales)** |
| **Low-Batch (`B=8`) Decode `P99 ITL`** | `18.6 ms` | **`5.6 ms`** | `9.8 ms` | **`3.8 ms`** |
| **High-Batch (`B=96`) Decode `P99 ITL`** | `28.4 ms` | `24.8 ms` ❌ | **`14.2 ms` ✅** | **`6.4 ms` ✅** |
| **`4,096`-Token Prefill `TTFT`** | `310 ms` | `265 ms` | **`148 ms` ✅** | **`68 ms` ✅** |
| **Coding/Math Accuracy Retention** | `100.0%` | `97.6%` | **`99.8%` ✅** | **`99.4%` ✅** |
| **Fleet Size & 3-Year TCO (`1,200 QPS`)** | `128× H200` (`$10.08M`) | `88× H200` (`$6.93M`) | **`64× H200` (`$5.04M` · `-50.0%`)** | **`16× B200` (`$1.82M` · `-81.9%`)** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Use `Block-Scaled W8A8 FP8` (Not `W4A16`) for High-Concurrency Hopper Pools ($B > 28$)**: Reserve `W4A16 AWQ` strictly for low-concurrency ($B \le 16$) or single-node memory-constrained deployments.
- [ ] **2. Keep MoE Router Gates & Normalization Accumulators in `FP32/BF16`**: Never quantize router logits to `4-bit` or `8-bit`.
- [ ] **3. Validate `NVFP4` with Domain-Specific Coding/Math/Tool-Call Golden Sets**: Enforce `<0.8%` accuracy delta before production rollout.
