# Experiment `#922`: Enterprise `128K–1M` Ultra-Long-Context `2D USP (Ulysses × ZigZag-Ring)` & 3-Tier KV Sizer (`#537` H5)

Reproducible analytical model comparing 1D Sequential Ring Attention (`50.0%` causal bubble, `19.50s` P99 TTFT @ `256K`, `9.60s` recompute penalty, `96× H200`, `$6.91M`) against `2D USP (Intra-Node NVLink Ulysses=8 × Cross-Node RDMA ZigZag-Ring=2)` + `L2 Host DDR5 Zero-Copy KV Restore` (`0.0%` causal bubble, `1.65s` TTFT `11.82×` faster, `96.0ms` restore `100×` faster, `24× H200`, `$1.73M`, saving `$5.18M / -75.0%` at `80 QPS @ 256K`).

```bash
python experiments/enterprise_long_context_2d_usp_ulysses_zigzag_tiered_kv_922/run.py
```
