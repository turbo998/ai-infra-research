# Experiment `#921`: Enterprise Heterogeneous GPU Fleet Role Assignment & Cross-Generation PD Disaggregation Sizer (`#536` H5)

Reproducible analytical model exploiting the identical `1,979 TFLOPS` FP8 compute of `H100 (80GB)` and `H200 (141GB)` by assigning `16× Legacy H100` to Prefill and `16× New H200` to Decode via `NVIDIA Dynamo NIXL`, cutting new H200 purchases by `-80.0%` (`80 → 16`, saving `$3.52M / -61.1%` at `700 QPS @ 16K/512`).

```bash
python experiments/enterprise_heterogeneous_gpu_pd_h100_b200_h200_mi325x_nixl_921/run.py
```
