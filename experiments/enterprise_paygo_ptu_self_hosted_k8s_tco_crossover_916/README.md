# Experiment `#916`: Enterprise `Serverless PAYGO` vs. `Provisioned PTU` vs. `Self-Hosted K8s` Full-Loaded TCO Crossover Sizer (`#531` H5)

Reproducible analytical model identifying the `26%` (`PAYGO -> PTU`) and `58% / 4.6B Tokens/mo` (`PTU -> Self-Hosted K8s`) utilization crossover points (including `$0.96M` 3-year 24×7 SRE staffing cost and `4.2×` diurnal peak-to-average ratios), showing how `24× H200` baseload + `6.8%` `PAYGO` peak spillover + nighttime batch backfill cuts 3-year TCO from `$5.52M–$6.48M` to `$2.28M` (`-$3.24M to -$4.20M`).

```bash
python experiments/enterprise_paygo_ptu_self_hosted_k8s_tco_crossover_916/run.py
```
