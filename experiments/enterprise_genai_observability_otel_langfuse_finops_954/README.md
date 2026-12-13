# Experiment `#954`: Enterprise GenAI Observability (`OTel GenAI + Langfuse v3 / Phoenix`) & Weighted Token FinOps Chargeback Sizer

Reproducible analytical model for `#954` (`#569` H5 Lab): evaluates self-hosted `Langfuse v3` on `ClickHouse Zstd(3)` (`14.2:1` compression, cutting 3-year observability cost `91.2%` from `$0.88M` to `$0.078M`) and `WCU` weighted token chargeback (`0.1×` cached input, `1.0×` uncached input, `4.0×` decode output, reclaiming `20× H200 = $1.44M` for `$2.25M` combined 3-year savings).

```powershell
python experiments\enterprise_genai_observability_otel_langfuse_finops_954\run.py
python -m unittest tests\test_enterprise_genai_observability_otel_langfuse_finops_954.py
```
