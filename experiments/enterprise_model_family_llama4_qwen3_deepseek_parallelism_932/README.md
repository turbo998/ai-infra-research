# Experiment `#932`: Enterprise Open-Weight Model Families (`70B Dense` vs. `Qwen3-235B-A22B` vs. `Llama-4 400B` vs. `DeepSeek 671B`) & `TP/PP/DP/EP` Sizer

Reproducible analytical model for `#932` (`#547` H5 Lab): compares total vs. active parameter footprints, single-stream `TPOT`, batch expert-union scaling, and `Attention-DP × Expert-EP` throughput gains.

```powershell
python experiments\enterprise_model_family_llama4_qwen3_deepseek_parallelism_932\run.py
python -m unittest tests\test_enterprise_model_family_llama4_qwen3_deepseek_parallelism_932.py
```
