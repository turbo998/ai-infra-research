# Experiment `#953`: Enterprise Post-Training & `GRPO RLVR` Selection (`veRL` vs. `slime` vs. `OpenRLHF`) & Disaggregated Rollout Sizer

Reproducible analytical model for `#953` (`#568` H5 Lab): evaluates accelerating $G=8$ group rollouts `4.2×` via `vLLM/SGLang FP8` prefix sharing and cutting `16K CoT` straggler bubbles from `58.5%` to `6.2%` via `Async Partial Rollout` (`MFU` `22.4% → 58.6%`, shrinking `64 → 32× H200` and saving `$2.31M / -50.0%`).

```powershell
python experiments\enterprise_post_training_grpo_verl_openrlhf_slime_953\run.py
python -m unittest tests\test_enterprise_post_training_grpo_verl_openrlhf_slime_953.py
```
