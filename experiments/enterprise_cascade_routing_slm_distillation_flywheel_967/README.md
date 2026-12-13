# Experiment `#967`: Enterprise Small-to-Large Model Cascade Routing (`RouteLLM` vs. `Logprob Margin Cascade`) & `SLM` Distillation Flywheel Sizer

Reproducible analytical model for `#967` (`#582` H5 Lab): evaluates offloading `72.0%` of enterprise traffic to a distilled `Qwen3-8B/14B FP8` pool (`4× H200`) with first-3-token logprob margin escalation to a `235B/671B` teacher pool (`16× H200`), retaining `98.8%` benchmark quality while shrinking the fleet from `64× H200 ($4.61M)` to `20× H200 ($1.44M, saving -$3.17M / -68.8%)`.

```powershell
python experiments\enterprise_cascade_routing_slm_distillation_flywheel_967\run.py
python -m unittest tests\test_enterprise_cascade_routing_slm_distillation_flywheel_967.py
```
