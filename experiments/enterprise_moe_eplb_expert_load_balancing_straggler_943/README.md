# Experiment `#943`: Enterprise MoE Dynamic Expert Load Balancing (`DeepSeek EPLB`) & `DeepEP` Straggler Sizer

Reproducible analytical model for `#943` (`#558` H5 Lab): evaluates synchronous `All-to-All` straggler stalls under `3.80×` domain hot-expert skew (`21.4 ms` `P99 ITL`, `44.6%` MFU) vs. `DeepSeek EPLB` (`8+1` slots per GPU using `+2.4 GB` HBM to replicate the `Top-32` hot experts, flattening skew to `1.08×`, cutting `P99 ITL` to `11.2 ms`, and shrinking `96 → 40× H200` to save `$4.03M`).

```powershell
python experiments\enterprise_moe_eplb_expert_load_balancing_straggler_943\run.py
python -m unittest tests\test_enterprise_moe_eplb_expert_load_balancing_straggler_943.py
```
