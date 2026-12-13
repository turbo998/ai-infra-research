# Experiment `#936`: Enterprise `Serverless PAYGO` vs. `Provisioned PTU` vs. `Self-Hosted K8s` Full-Loaded TCO Crossover & `P80/P20` Spillover Sizer

Reproducible analytical model for `#936` (`#551` H5 Lab): computes the `u = 26%` (`PAYGO → PTU`) and `u = 58%` (`PTU → Self-Hosted K8s`, including `$0.96M` 3-year SRE labor) crossovers and the `P80` (`24× H200` covering `93.2%` token volume) + `6.8%` `PAYGO` burst hybrid architecture (`$2.28M`, saving `$3.29M–$4.20M`).

```powershell
python experiments\enterprise_paygo_ptu_k8s_tco_crossover_spillover_936\run.py
python -m unittest tests\test_enterprise_paygo_ptu_k8s_tco_crossover_spillover_936.py
```
