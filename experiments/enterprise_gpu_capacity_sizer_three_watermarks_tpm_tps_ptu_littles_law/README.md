# Experiment #836: Enterprise 3-Watermark GPU Sizer, TPM/TPS/PTU Conversion & Little's Law SLA Model

Reproduces the quantitative metrics for Guide `#836` (`enterprise-gpu-capacity-sizer-three-watermarks-tpm-tps-ptu-littles-law-faq.md`):
- **Three-Watermark GPU Sizing (`N_GPU = max(N_mem=32, N_bw=40, N_compute=28) = 40× H200`)**: Replaces naive 3x over-padded sizing (`96× H200`, `$6.91M`) or mean-TPS under-sizing (`58.8%` Goodput), achieving **`99.6%` SLA Goodput (`P99 TTFT = 340ms`, `P99 TPOT = 13.8ms`)** across `400 QPS` (`8K In / 512 Out`, `B_active = 3,144` via Little's Law).
- **Exact TPM / TPS / PTU Normalization & KV Compression**: Combines `82.0%` Prefix Cache hit rate (`208.9M` raw TPM -> **`99.9M` Weighted TPM / `333` PTUs**) with `DeepSeek MLA FP8` (`35.14 KB/tok`, `4.66×` smaller than `GQA-8` and `74.6×` smaller than `MHA`), cutting 3-year GPU TCO from `$6.91M` to **`$2.88M` (saving `$4.03M / -58.3%`)**.
