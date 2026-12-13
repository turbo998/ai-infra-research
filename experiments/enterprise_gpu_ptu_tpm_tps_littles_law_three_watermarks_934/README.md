# Experiment `#934`: Enterprise 3-Watermark GPU Sizer (`N_GPU = max(N_VRAM, N_BW, N_Comp)`), `TPM/TPS/PTU` Conversion & `Little's Law` Concurrency

Reproducible analytical model for `#934` (`#549` H5 Lab): computes Little's Law active concurrency (`2,205` slots), the three GPU watermarks (`max(28, 4, 32) = 32× H200`), and `80%` prefix-discounted cloud `PTU` reservations (`672 → 292 PTUs`).

```powershell
python experiments\enterprise_gpu_ptu_tpm_tps_littles_law_three_watermarks_934\run.py
python -m unittest tests\test_enterprise_gpu_ptu_tpm_tps_littles_law_three_watermarks_934.py
```
