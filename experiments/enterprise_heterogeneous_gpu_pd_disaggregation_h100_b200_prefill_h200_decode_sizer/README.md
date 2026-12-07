# Experiment #842: Enterprise Heterogeneous GPU PD Disaggregation (`H100 / B200` Prefill × `H200 / MI325X` Decode) Sizer

Reproduces the quantitative metrics for Guide `#842` (`enterprise-heterogeneous-gpu-pd-disaggregation-h100-b200-prefill-h200-decode-sizer-faq.md`):
- **Hardware Specialization by Phase (`700 QPS @ 16K`)**: Matches compute-bound Prefill (`16× H100 80GB FP8` at `1,979 TFLOPS` where `H100` equals `H200` compute at lower CapEx) with memory-bandwidth/capacity-bound Decode (`16× H200 141GB HBM3e` at `4.8 TB/s`).
- **TCO & SLA Impact**: Cuts `P99 TTFT` from `1,180ms` to **`240ms`** and `P99 ITL` from `52.0ms` to **`11.8ms` (`99.6%` Goodput)** while shrinking fleet spend from homogeneous `80× H200` (`$5.76M`) to **`16× H100 + 16× H200` (`$2.24M`, saving `$3.52M / -61.1%` over 3 years)**.
