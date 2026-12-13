# Experiment `#947`: Enterprise Multi-Tenant LoRA Serving (`vLLM V1` vs. `SGLang` vs. `TensorRT-LLM` vs. `Cloud Dedicated`) Sizer

Reproducible analytical model for `#947` (`#562` H5 Lab): compares `150` merged `70B` silos (`10,500 GB` weights, `120× H200 = $8.64M`) against a shared `70B FP8` base + `S-LoRA` Pinned Host DDR5 pool (`616 GB` total weight memory `-94.1%`, `2.4 ms` PCIe Gen5 swap, `24× H200 = $1.73M`, saving `$6.91M / -80.0%`).

```powershell
python experiments\enterprise_vllm_sglang_trtllm_multitenant_lora_serving_947\run.py
python -m unittest tests\test_enterprise_vllm_sglang_trtllm_multitenant_lora_serving_947.py
```
