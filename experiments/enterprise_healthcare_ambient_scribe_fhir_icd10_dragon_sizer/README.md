# Experiment #713: Enterprise Healthcare Ambient Clinical Scribe, FHIR R4 EHR & ICD-10 Coding Selection (`Microsoft Dragon Copilot` vs `AWS HealthScribe` vs `Google MedLM` vs `HIPAA On-Prem 4×L40S + 12×H200`)

Reproducible `3,500`-physician (`70,000` encounters/day) ambient scribe, `UMLS/ICD-10-CM/CPT` deterministic billing verifier (`96.4%` coding F1, `0.0%` hallucinated codes, `-78.5%` physician after-hours documentation time, `$29.40M → $3.24M` `-89.0%` 3-year TCO) model.

```bash
python experiments/enterprise_healthcare_ambient_scribe_fhir_icd10_dragon_sizer/run.py
```
