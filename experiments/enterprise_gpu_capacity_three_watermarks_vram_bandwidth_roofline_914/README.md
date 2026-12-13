# Experiment `#914`: Enterprise GPU Capacity Sizer Three-Watermark Bible (`#529` H5)

Reproducible analytical model implementing the Three-Watermark GPU Sizing Equations (`N_GPU = max(N_VRAM, N_BW, N_Compute)`), comparing `MHA (2,621 KB/tok)` vs. `GQA-8 (163.8 KB/tok)` vs. `DeepSeek MLA (35.1 KB/tok)` KV Cache footprints, and compressing a `500 QPS @ 8K/512` `70B` fleet from `88× H200` (`$6.34M`) to `28× H200` (`$2.02M`, saving `$4.32M / -68.2%`).

```bash
python experiments/enterprise_gpu_capacity_three_watermarks_vram_bandwidth_roofline_914/run.py
```
