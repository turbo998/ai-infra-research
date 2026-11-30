# Enterprise LLM Precision & Quantization Architecture Sizer (`#687`)

Reproducible analytical model for **Playbook `#687`**:
- **Precision Tiers Modeled (`72B` Dense LLM at `180 QPS` Peak, `L_in = 6,144`, `L_out = 512`)**:
  1. `BF16 (W16A16 + KV16)`: `144.0 GB` weights, `320 KB/tok` KV (`2.031 GB` per `6,656`-tok stream), `84× H200` (`$1.84M/yr`).
  2. `FP8 Dynamic E4M3 (W8A8 + FP8-KV w/ Per-Head Scaling)`: `72.0 GB` weights, `160 KB/tok` KV (`1.016 GB/stream`), `1,180 TFLOPS` effective Prefill on `H200`, `40× H200` (`$914.2K/yr`, `-50.3%` TCO, `-0.3 pts` accuracy delta).
  3. `INT4 Weight-Only AWQ/GPTQ (W4A16-g128 + FP8-KV)`: `38.2 GB` weights, uses `16-bit` Tensor Cores with `13.7%` dequantization overhead — wins at low Decode batch (`B < 44` on `H200`), but loses to `FP8 W8A8` at high concurrency (`B >= 44`) and long Prefill!
  4. `Blackwell Native NVFP4 (W4A4-E2M1 + FP8-KV + FP8 Router/Attn)`: `40.5 GB` weights, native `FP4` Tensor Cores (`2,850 TFLOPS` effective on `B200`), `18× B200` (`$567.7K/yr`, `-69.1%` TCO vs. `BF16`).

## Run
```bash
python experiments/enterprise_llm_quantization_precision_matrix_fp8_int4_nvfp4_kv_sizer/run.py
```
