# Experiment `#781`: Next-Gen Rack-Scale SuperPod (`GB200/GB300 NVL72`) vs. 8-GPU `H200/B200` MoE Sizer

Reproducible capacity, latency, and 3-year TCO model for `1,200 QPS` `DeepSeek-671B` Sparse MoE inference comparing **16× 8-GPU `H200 SXM` Nodes (`128× H200`, `$10.08M`)**, **8× 8-GPU `HGX B200` Nodes (`64× B200`, `$6.72M`)**, and **`NVIDIA GB200/GB300 NVL72` (`36× B200` active slice in a 72-GPU `1.8 TB/s` NVLink5 domain + `NVFP4`, `8,450 tok/s/GPU`, `6.8ms P99 ITL`, `$3.96M` 3-yr TCO)**.

## Run

```bash
python experiments/enterprise_gb200_gb300_nvl72_vs_h200_b200_rack_scale_moe_sizer/run.py
```
