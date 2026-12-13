# Experiment `#949`: Enterprise Long-Context (`128K–1M`) & Multimodal Cluster Selection (`Dynamo EPD + Mooncake` vs. `SGLang` vs. `vLLM V1`) Sizer

Reproducible analytical model for `#949` (`#564` H5 Lab): compares monolithic colocated `88× H200` (`$6.34M`, `38.4%` ViT TP=8 bubble, `3,450 ms` `128K` TTFT) against a heterogeneous `EPD` 3-way split (`8× L40S ViT + 12× H100 2D-USP Prefill + 12× H200 Decode + Mooncake L2 DDR5` = `32 GPUs`, `$2.12M`, `540 ms` fresh TTFT / `48 ms` L2 restore, saving `$4.22M / -66.6%`).

```powershell
python experiments\enterprise_long_context_multimodal_cluster_selection_949\run.py
python -m unittest tests\test_enterprise_long_context_multimodal_cluster_selection_949.py
```
