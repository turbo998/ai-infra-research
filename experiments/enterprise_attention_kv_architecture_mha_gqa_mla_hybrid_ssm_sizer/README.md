# Experiment `#693`: Enterprise Attention & State Cache Architecture Selection (`MHA` vs. `GQA-8` vs. `DeepSeek MLA` vs. `3:1 Hybrid Linear Attention / Mamba-2`) & `64K–256K` GPU Sizer

Reproducible analytical model comparing exact per-token KV cache footprint, Three-Watermark (`N_mem`, `N_bw`, `N_comp`) displacement, cross-node PD RDMA KV transfer bandwidth, and 3-year fleet TCO across `MHA`, `GQA-8 (BF16/FP8)`, `DeepSeek MLA (FP8)`, and `3:1 Hybrid Linear/Mamba-2 + GQA-8`.

## Run & Verify

```bash
python experiments/enterprise_attention_kv_architecture_mha_gqa_mla_hybrid_ssm_sizer/run.py
python -m unittest tests/test_enterprise_attention_kv_architecture_mha_gqa_mla_hybrid_ssm_sizer.py
```

## Key Quantitative Outputs (`results.json`)

- **Per-Token KV Footprint**: `MHA BF16` `2,560 KiB/tok` (`160.0 GiB @ 64K`) → `GQA-8 BF16` `320 KiB/tok` (`20.0 GiB`) → `GQA-8 FP8` `160 KiB/tok` (`10.0 GiB`) → `3:1 Hybrid FP8` `40.0 KiB/tok + 18 MiB SSM` (`2.52 GiB`) → `DeepSeek MLA FP8` `34.31 KiB/tok` (`2.14 GiB`, **`4.66×` smaller than `GQA-8 FP8` and `9.35×` smaller than `GQA-8 BF16`**).
- **PD Disaggregation RDMA Bandwidth (`150 QPS` @ `64K`, `60%` Prefix Hit)**: Cuts cluster KV transfer bandwidth from `1,228.8 GB/s` (`GQA-8 BF16`) and `614.4 GB/s` (`GQA-8 FP8`) to **`131.8 GB/s` (`MLA FP8`, `-78.5%`)**.
- **Fleet Reduction (`150 QPS` @ `64K` Enterprise RAG)**: Slashes required `H200` GPUs from `96× H200` (`Scheme A`) to **`28× H200` (`12P + 16D`, `-70.8%` GPUs, `310 ms` `P99 TTFT` `9.48×` faster, `14.6 ms` `P99 TPOT` `4.68×` faster, `99.6%` Goodput, saving `$4,436,592` over 3 years)**.
