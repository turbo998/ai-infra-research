# Experiment `#969`: Enterprise LLM Evals, CI/CD Regression Gates & Automated Red-Teaming (`Promptfoo / PyRIT / Garak` vs. `Ragas` & `14B` Rubric Judge) Sizer

Reproducible analytical model for `#969` (`#584` H5 Lab): evaluates a 2-tier evaluation funnel (`65%` deterministic code/AST assertions in `Promptfoo` + `35%` calibrated `Qwen3-14B / Prometheus-2 FP8` binary rubric judge on `4× L40S`), achieving `0.94` Spearman correlation with human experts, cutting PR regression gate time `19.3×` (`270 min → 14 min`), and reducing 3-year eval TCO from `$1.85M` to `$0.15M` (`-$1.70M / -91.9%`).

```powershell
python experiments\enterprise_llm_evals_redteaming_judge_sizer_969\run.py
python -m unittest tests\test_enterprise_llm_evals_redteaming_judge_sizer_969.py
```
