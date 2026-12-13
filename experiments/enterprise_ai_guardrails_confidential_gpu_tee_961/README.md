# Experiment `#961`: Enterprise Real-Time AI Guardrails (`Prompt Shield` vs. `Llama-Guard-3` vs. `DeBERTa`) & Confidential GPU `TEE` Sizer

Reproducible analytical model for `#961` (`#576` H5 Lab): evaluates a speculative parallel dual-gate guardrail (`4.2 ms` Gateway ONNX `DeBERTa-v3` + parallel `Llama-Guard-3-8B FP8` on `2× L40S` hidden behind `180 ms` main-model prefill + `20`-token sliding-window output audit), cutting exposed `TTFT` tax `76.2×` (`320 ms → 4.2 ms`) and shrinking guardrail GPUs from `24× H200 ($1.73M)` to `2× L40S ($0.042M, saving -$1.69M / -97.6%)`.

```powershell
python experiments\enterprise_ai_guardrails_confidential_gpu_tee_961\run.py
python -m unittest tests\test_enterprise_ai_guardrails_confidential_gpu_tee_961.py
```
