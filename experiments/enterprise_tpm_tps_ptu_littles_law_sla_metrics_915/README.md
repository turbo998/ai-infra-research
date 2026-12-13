# Experiment `#915` (`530th` H5 Milestone): Enterprise `TPM / TPS / QPS / PTU` Conversion, `Little's Law` & Five-Scenario SLA Metrics Sizer

Reproducible analytical model linking `QPS`, single-stream `TPS (1/TPOT)`, system `Input/Output TPS & TPM`, weighted cloud `PTU`, `Little's Law` active concurrency (`B_active = QPS × E2EL`), and `Goodput`-adjusted `$/1M Effective Tokens` across 5 enterprise scenarios (`72 → 28× H200`, saving `$3.16M / -61.1%`).

```bash
python experiments/enterprise_tpm_tps_ptu_littles_law_sla_metrics_915/run.py
```
