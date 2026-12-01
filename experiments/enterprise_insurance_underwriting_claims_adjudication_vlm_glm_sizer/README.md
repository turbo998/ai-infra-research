# Experiment #721: Enterprise Insurance Underwriting, Actuarial Triage & Automated Claims Adjudication Selection

Reproducible `450K claims/month` P&C and health claims sizer comparing commercial InsurTech SaaS (`$8.40M`), cloud VLM APIs (`$6.48M`), and a **Neuro-Symbolic Claims Factory (`4× L40S` damage/fraud detector + `12× H200` `Qwen2.5-VL-72B` policy clause extractor + deterministic Actuarial GLM/Drools payout calculator)**: `74.5%` straight-through processing (`STP`), `0.0%` deductible/sublimit overpayment error, `98.4%` synthetic photo fraud catch, and `$1.95M` (`-76.8%`) 3-year TCO.

```bash
python experiments/enterprise_insurance_underwriting_claims_adjudication_vlm_glm_sizer/run.py
```
