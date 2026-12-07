# Experiment #844: Enterprise Model Quantization (`BF16` vs. `Block-Scaled FP8` vs. `W4A16 AWQ` vs. `Blackwell NVFP4`) & KV Calibration Sizer

Reproduces the quantitative metrics for Guide `#844` (`enterprise-quantization-bf16-fp8-w4a16-nvfp4-kv-calibration-tco-sizer-faq.md`):
- **`W8A8 Block-Scaled FP8` vs. `W4A16 AWQ` Crossover (`B_dequant = 24`)**: Demonstrates why `W4A16 AWQ` wins at low batch sizes ($B \le 24$) via 4-bit weight reads, whereas `W8A8 Block-Scaled FP8` wins at high production concurrency ($B > 24$) by executing directly on 2× faster FP8 Tensor Cores without on-the-fly BF16 dequantization overhead.
- **Fleet & 3-Year TCO Impact (`900 QPS` `671B MoE`)**: Compresses the cluster from `128× H200 BF16` (`$9.22M`) to **`48× H200 Block-FP8` (`$3.46M`, saving `$5.76M / -62.5%` at `99.8%` accuracy retention)** or **`24× B200 NVFP4` (`$2.74M`, saving `$6.48M / -70.3%` at `99.4%` accuracy retention)**.
