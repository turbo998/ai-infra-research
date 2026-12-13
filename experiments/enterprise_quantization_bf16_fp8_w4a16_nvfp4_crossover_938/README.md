# Experiment `#938`: Enterprise Quantization Selection (`BF16` vs. `128×128 Block-FP8` vs. `W4A16 AWQ` vs. `Blackwell NVFP4`) & `Batch=24` Dequantization Crossover Sizer

Reproducible analytical model for `#938` (`#553` H5 Lab): quantifies the `Batch = 24` crossover where native `W8A8 Block-FP8` (`1,979 TFLOPS`) overtakes `W4A16 AWQ` (`989 TFLOPS` + register dequantization) by `+32%`, and compares `48× H200 Block-FP8` (`$3.46M`) and `24× B200 NVFP4` (`$2.74M`) against `128× H200 BF16` (`$9.22M`).

```powershell
python experiments\enterprise_quantization_bf16_fp8_w4a16_nvfp4_crossover_938\run.py
python -m unittest tests\test_enterprise_quantization_bf16_fp8_w4a16_nvfp4_crossover_938.py
```
