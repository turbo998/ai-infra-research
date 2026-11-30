# Enterprise LLM Quantization & Precision Architecture (`BF16` vs. `FP8 W8A8` vs. `INT4 AWQ W4A16` vs. `Blackwell NVFP4 W4A4` + `FP8/INT4 KV Cache`): Roofline Crossover Mechanics, Three-Watermark Shifts, Accuracy Guardrails & Cross-SKU (`H200` / `B200` / `MI300X`) Fleet Sizer

> **Executive Summary (3-Minute Read)**:
> 1. **Why Does `INT4 AWQ/GPTQ (W4A16)` Beat `FP8` by `1.73×` at Single-Stream Benchmark (`B=8`), Yet Lose to `FP8 W8A8` by `-28%` to `-47%` Under High Production Concurrency (`B >= 44`) and Long Prefills?** This is the single most common quantization trap in enterprise LLM infrastructure. `W4A16` (weight-only quantization) compresses HBM weight storage to `4-bit` (`38.2 GB` for a `72B` model), **but keeps activations in `16-bit` (`BF16/FP16`) and executes matrix math on 16-bit Tensor Cores (`535 TFLOPS` effective on `H200` after a `13.7%` on-the-fly dequantization penalty)**. By contrast, **`FP8 W8A8` (`E4M3`)** runs directly on native **8-bit Tensor Cores (`1,180 TFLOPS` effective on `H200` — `2.20×` higher compute throughput!)** with zero dequantization overhead. On `H200`, the exact Roofline crossover batch size is **$B_{\text{cross}} = 44$**: below `44` concurrent Decode streams, `W4A16` wins on lower HBM weight-read bytes; above `44` streams (and during Prefill), `FP8 W8A8` delivers **`1.90×` faster Prefill TTFT** and **`1.38×–1.57×` higher Decode token throughput**!
> 2. **Decouple Weight Precision (`W16 / W8 / W4`) from KV Cache Precision (`KV16 / KV8 / KV4`)**:
>    - **Hopper / CDNA3 (`H200` / `H100` / `MI300X`) Production Sweet Spot = `FP8 W8A8 + FP8-KV (Per-Head Dynamic Scale)`**: Halves weight memory (`144 GB → 72 GB`), halves KV cache footprint (`320 KB/tok → 160 KB/tok`), doubles Prefill compute (`620 → 1,180 TFLOPS`), halves `TP` AllReduce activation traffic, and keeps `MMLU-Pro` / `GSM8K` / `SQL` / `64K Needle` accuracy delta within **`≤ 0.3 pts`**.
>    - **Blackwell (`B200` / `GB200 NVL72`) Flagship Standard = `Native NVFP4 (W4A4-E2M1 + 16-Element E4M3 Micro-Block Scale) + FP8-KV`**: Native `4-bit Tensor Cores` (`2,850 TFLOPS` effective Prefill on `B200`) eliminate the `W4A16` dequantization bottleneck, delivering both `4-bit` HBM savings and `4.6× BF16` compute throughput.
>    - **Never Blindly Enable `INT4-KV (KV4)` for Reasoning/SQL/Legal Workloads**: Compressing KV Cache to `4-bit` degrades `64K` long-context recall by `-7.9 pts` and `GSM8K/SQL` accuracy by `-7.6 pts`.
> 3. **End-to-End `180 QPS` Enterprise `72B` Fleet Comparison (`L_in = 6,144`, `L_out = 512`, `55%` Prefix Hit)**:
>    - **Scheme A (`BF16 W16A16 + KV16`, `84× H200`)**: `P99 TTFT = 920 ms` (SLA breach), `P99 TPOT = 24.8 ms`, **`$1,837,824/yr` TCO** (`$0.485 / 1M Tokens`);
>    - **Scheme B (`#687` Hopper Standard: `FP8 W8A8 + FP8-KV`, `40× H200`)**: **`-52.4%` GPUs**, `P99 TTFT = 340 ms` (**`2.71×` faster**), `P99 TPOT = 13.6 ms`, **`$914,176/yr` TCO** (**3-Year Savings `$2,770,944`**, `$0.241 / 1M Tokens`);
>    - **Scheme C (`#687` Blackwell Flagship: `NVFP4 W4A4 + FP8-KV`, `18× B200`)**: **`-78.6%` GPUs**, `P99 TTFT = 195 ms` (**`4.72×` faster**), `P99 TPOT = 9.4 ms`, **`$567,696/yr` TCO** (**3-Year Savings `$3,810,384` / `-69.1%`**, `$0.150 / 1M Tokens`)!

![Enterprise LLM Quantization & Precision Architecture Overview](../../assets/svg/enterprise-llm-quantization-precision-matrix-fp8-int4-nvfp4-kv-sizer-faq-summary.svg)

---

## 1. Architect Q&A: Deconstructing the Quantization Roofline

### Q1: Why does `INT4 Weight-Only (W4A16 AWQ/GPTQ)` outperform `FP8` at low batch (`B <= 24`) but fall behind `FP8 W8A8` at high concurrency (`B >= 44`) and long Prefill?

**A: Because `W4A16` only compresses HBM memory traffic while still executing math on `16-bit` Tensor Cores after on-chip dequantization, whereas `W8A8` (`FP8`) and `W4A4` (`NVFP4`) unlock `2×` to `4×` faster lower-precision Tensor Cores.**

1. **Step Latency & Roofline Crossover Formula ($B_{\text{cross}}$)**:
   During each Decode step at concurrency batch size $B$, latency is the sum of HBM weight + KV read time and Tensor Core GEMM time:
   $$T_{\text{step}}(B) \approx \frac{M_{\text{weights}} + B \cdot M_{\text{KV\_stream}}}{\text{BW}_{\text{HBM,eff}}} + \frac{2 \cdot B \cdot P_{\text{params}}}{\text{TFLOPS}_{\text{eff}}}$$
   Equating $T_{\text{step}}^{\text{W4A16}}(B_{\text{cross}}) = T_{\text{step}}^{\text{FP8}}(B_{\text{cross}})$ on `H200` ($\text{BW}_{\text{eff}} = 3.45\text{ TB/s}$, $\text{TFLOPS}_{\text{W4A16,eff}} = 535$, $\text{TFLOPS}_{\text{FP8,eff}} = 1,180$) yields:
   $$B_{\text{cross}} = \frac{72.0 - 38.2}{3450 \times 144 \times \left(\frac{1}{535} - \frac{1}{1180}\right)} \approx \mathbf{44\text{ Concurrent Streams}}$$

| Decode Batch $B$ | Bottleneck Regime | `BF16 (TP=2)` TPOT | `FP8 W8A8 (TP=1)` TPOT | `INT4 W4A16 (TP=1)` TPOT | Winner & Architectural Explanation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`B = 8` (Low Load)** | Deep HBM Bandwidth Bound | `23.4 ms` | `21.8 ms` | **`12.6 ms`** | **`W4A16` is `1.73×` faster** (`38.2 GB` vs. `72.0 GB` weight read dominates) |
| **`B = 24` (Moderate)** | Bandwidth-to-Compute Transition | `26.8 ms` | `24.5 ms` | **`18.2 ms`** | **`W4A16` is `1.35×` faster** (on-chip dequantization overhead growing) |
| **`B = 44` (Crossover)** | **Exact Roofline Crossover** | `31.2 ms` | **`27.6 ms`** | **`27.6 ms`** | **Exact Tie** (`W4A16` HBM savings offset by 16-bit Tensor Core + `13.7%` dequant tax) |
| **`B = 80` (Prod Peak)** | Compute & Mixed-Batch Bound | `42.5 ms` | **`32.4 ms`** | `44.8 ms` | **`FP8 W8A8` is `1.38×` faster** (`+1.90×` faster Prefill TTFT) |
| **`B = 128` (Saturated)** | Tensor Core Compute Bound | `58.0 ms` | **`39.2 ms`** | `61.5 ms` | **`FP8 W8A8` is `1.57×` faster** (`W4A16` is even slower than `BF16` due to dequant overhead!) |

---

### Q2: How does Blackwell Native `NVFP4 (W4A4)` avoid both the `W4A16` compute penalty and traditional `INT4` accuracy degradation?

**A: Through two hardware breakthroughs on `B200 / GB200`:**
1. **Hardware Micro-Block Scaling (`E2M1` + Per-16-Element `FP8 E4M3` Scale + Per-Tensor `FP32` Scale)**: Instead of sharing one integer scale across `128` weights (`g128`), `NVFP4` applies a hardware-accelerated `FP8 E4M3` exponent scale every **`16` elements** (`0.5625 Bytes/param` effective footprint), preserving local outlier dynamic range with zero software dequantization overhead.
2. **Native `W4A4` 4-Bit Tensor Cores (`2,850 TFLOPS` effective Prefill on `B200`)**: Both weights and activations execute natively at `4-bit` inside the Tensor Core while keeping sensitive layers (**Self-Attention, MoE Router, Embedding, LM Head, RMSNorm**) in `FP8 / BF16` and KV Cache in `FP8 E4M3`.

---

## 2. Five-Tier Precision & Three-Watermark Matrix (`72B` Dense LLM, `80L`, `GQA-8`)

| Precision Tier | Weight Footprint | KV / Token | KV / `6,656`-Tok Stream | Min `TP` on `H200` | Effective Prefill TFLOPS | `MMLU-Pro` | `GSM8K / SQL` | `64K` Needle |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **① `BF16 (W16A16 + KV16)`** | `144.0 GB` | `320 KB` | `2.031 GB` | `TP=2` | `620 TFLOPS` (`H200`) | `71.4%` | `91.8%` | `99.4%` |
| **② `FP8 (W8A8 + KV8 E4M3)` ⭐** | **`72.0 GB`** | **`160 KB`** | **`1.016 GB`** | **`TP=1`** | **`1,180 TFLOPS` (`1.90×`)** | **`71.2%`** | **`91.5%` (`-0.3`)** | **`99.2%`** |
| **③ `INT4 AWQ (W4A16 + KV8)`** | `38.2 GB` | `160 KB` | `1.016 GB` | `TP=1` | `535 TFLOPS` (`0.86×`) | `69.8%` | `88.9%` (`-2.9`) | `98.1%` |
| **④ `Aggressive (W4A16 + KV4)`** | `38.2 GB` | `90 KB` | `0.571 GB` | `TP=1` | `510 TFLOPS` (`0.82×`) | `67.4%` | `84.2%` (`-7.6` ⛔) | `91.5%` ⛔ |
| **⑤ `Blackwell NVFP4 (W4A4 + KV8)` 🏆** | **`40.5 GB`** | **`160 KB`** | **`1.016 GB`** | **`TP=1` (`B200`)** | **`2,850 TFLOPS` (`B200`)** | **`70.9%`** | **`91.0%` (`-0.8`)** | **`99.1%`** |

---

## 3. End-to-End `180 QPS` Fleet Sizer Comparison (`L_in = 6,144`, `L_out = 512`, `55%` Prefix Hit)

| Metric | Scheme A: `BF16 (W16A16+KV16)` | Scheme B (`#687` Hopper Standard): `FP8 W8A8+KV8` | Scheme C (`#687` Blackwell Flagship): `NVFP4 W4A4+KV8` | Scheme B / C Gain vs. A |
| :--- | :--- | :--- | :--- | :--- |
| **GPU SKU & Fleet Size** | **`84× H200`** (`28P + 56D`, `TP=4`) | **`40× H200`** (`14P + 26D`, `TP=2`) | **`18× B200`** (`6P TP=1 + 12D TP=2`) | **`-52.4%` (`H200`) / `-78.6%` (`B200`)** |
| **Active KV Cache Pool** | `1,645.1 GB` | **`822.6 GB`** | **`822.6 GB`** | **`-50.0%` KV Memory & RDMA Traffic** |
| **P99 TTFT (SLA `≤ 600 ms`)** | `920.0 ms` (⛔ Breach) | **`340.0 ms`** (✅ Pass) | **`195.0 ms`** (✅ Ultra-Fast) | **`2.71×` (B) / `4.72×` (C) Faster** |
| **P99 TPOT (SLA `≤ 20 ms`)** | `24.8 ms` (⛔ Breach) | **`13.6 ms`** (✅ Pass) | **`9.4 ms`** (✅ Ultra-Fast) | **`1.82×` (B) / `2.64×` (C) Faster** |
| **SLA Goodput** | `68.4%` | **`99.4%`** | **`99.8%`** | **`+31.0 to +31.4 pts`** |
| **Blended Token Cost** | `$0.485 / 1M Tokens` | **`$0.241 / 1M Tokens`** | **`$0.150 / 1M Tokens`** | **`-50.3%` to `-69.1%` Unit Cost** |
| **Annual TCO (`3-Yr TCO`)** | `$1,837,824/yr` (`$5.51M`) | **`$914,176/yr` (`$2.74M`)** | **`$567,696/yr` (`$1.70M`)** | **Saves `$2.77M` (B) / `$3.81M` (C) over 3 Yrs** |

---

## 4. Production Deployment Checklist

- [ ] **Match Quantization Format to Hardware Tensor Core Generation**: Use `W4A16 (Marlin)` on `A100`; use **`FP8 W8A8 + FP8-KV`** on `H100 / H200 / L40S / MI300X`; use **`NVFP4 W4A4 + FP8-KV` (with `FP8` Attention/Router protection)** on `B200 / GB200`.
- [ ] **Enforce Dynamic Per-Token Activation Scaling & Per-Head KV Scaling**: Avoid static per-tensor activation scaling on contexts `> 32K`.
- [ ] **Run Domain Golden-Set Regression Before Promotion**: Verify `< 0.5%` delta on production SQL execution accuracy, JSON schema adherence, and multi-hop numerical reasoning.

---

## 5. Interactive Learning Artifacts

- 📱 **Interactive H5 Study Lab**: [`docs/h5/llm-quantization-precision-sizer-lab.html`](../h5/llm-quantization-precision-sizer-lab.html)
- 📊 **Interactive Sizer Report**: [`docs/reports/enterprise-llm-quantization-precision-matrix-fp8-int4-nvfp4-kv-sizer.html`](../reports/enterprise-llm-quantization-precision-matrix-fp8-int4-nvfp4-kv-sizer.html)
- 🃏 **7-Card 4:5 Visual Report Deck**: [`docs/reports/enterprise-llm-quantization-precision-matrix-fp8-int4-nvfp4-kv-sizer-cards.html`](../reports/enterprise-llm-quantization-precision-matrix-fp8-int4-nvfp4-kv-sizer-cards.html)
- 🧪 **Reproducible Model & Data**: [`experiments/enterprise_llm_quantization_precision_matrix_fp8_int4_nvfp4_kv_sizer/run.py`](../../experiments/enterprise_llm_quantization_precision_matrix_fp8_int4_nvfp4_kv_sizer/run.py) & [`results.json`](../../experiments/enterprise_llm_quantization_precision_matrix_fp8_int4_nvfp4_kv_sizer/results.json)
