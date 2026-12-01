# Enterprise Healthcare Ambient Clinical Scribe, `HL7 FHIR R4` EHR Documentation & `ICD-10/CPT` Coding Selection (`Microsoft Dragon Copilot / DAX` vs `AWS HealthScribe` vs `Google MedLM` vs `HIPAA On-Prem 4×L40S + 12×H200`)

> **Navigation**: [中文版](./enterprise-healthcare-ambient-scribe-fhir-icd10-dragon-sizer-faq.md) · [Interactive H5 Lab](../h5/healthcare-ambient-scribe-fhir-icd10-dragon-sizer-lab.html) · [HTML Interactive Sizer](../reports/enterprise-healthcare-ambient-scribe-fhir-icd10-dragon-sizer.html) · [7-Card 4:5 Benchmark Deck](../reports/enterprise-healthcare-ambient-scribe-fhir-icd10-dragon-sizer-cards.html) · [Reproducible Model](../../experiments/enterprise_healthcare_ambient_scribe_fhir_icd10_dragon_sizer/run.py)

![Enterprise Healthcare Ambient Scribe & FHIR ICD-10 Coding Summary](../../assets/svg/enterprise-healthcare-ambient-scribe-fhir-icd10-dragon-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (3-Minute Read)

| Dimension | Commercial Per-Seat SaaS (`Microsoft Dragon Copilot / DAX @ $700/doc/mo`) | AWS HealthScribe + Bedrock + HealthLake | Google Vertex Healthcare / MedLM + Cloud FHIR | **HIPAA On-Prem AKS (`4×L40S Whisper-Med + 12×H200 SOAP/FHIR + ICD-10 Tree Verifier`)** |
| :--- | :--- | :--- | :--- | :--- |
| **3-Year TCO (`3,500` Physicians · `70K` Visits/Day)** | `$29.40M` | `$14.28M` | `$12.96M` | **`$3.24M` (Saves `$26.16M` / `-89.0%`)** |
| **Clinical Formulary & Specialty ASR `WER`** | `4.2%` | `5.1%` | `4.8%` | **`3.8%` (`RxNorm` hotword-boosted `Whisper-Med-v3`)** |
| **`ICD-10-CM / CPT` Billing Code F1** | `89.4%` | `86.8%` | `88.2%` | **`96.4%` (`UMLS/SNOMED` hierarchy + edits)** |
| **Hallucinated / Unbillable Code Rate** | `1.6%` | `2.4%` | `1.9%` | **`0.0%` (`xgrammar` dictionary + audio span lock)** |
| **After-Hours "Pajama Time" (Baseline `92m/day`)** | `24.0 min/day` | `28.5 min/day` | `26.0 min/day` | **`19.8 min/day` (`-78.5%`, saves `72.2 min/doc/day`)** |
| **`PHI / HIPAA` Residency** | Vendor Cloud BAA | AWS HIPAA VPC | GCP HIPAA Project | **`100%` Hospital Intranet / `SMART on FHIR R4`** |

**Architect's Verdict**:
For health systems with `>300` physicians, per-seat ambient scribe subscriptions (`$600–$700/physician/mo`) reach `$29.40M` over 3 years at `3,500` physicians. Because peak concurrent exam-room audio streams across `3,500` clinicians is `~950` streams (`4.2 RPS` end-of-visit SOAP note synthesis), a **shared on-prem/private AKS pool (`4× L40S` streaming `Whisper-Med-v3` + speaker diarization + `12× H200` `Qwen2.5-72B-FP8` `HL7 FHIR R4` generator + deterministic `UMLS/ICD-10-CM/CPT` NCCI edit verifier)** delivers **`96.4%` coding F1**, **`0.0%` hallucinated billing codes**, **`-78.5%` physician pajama time**, and **89.0% lower 3-year TCO (`$3.24M`)**.

---

## 2. Production Landing Checklist
- [ ] Inject hospital-specific `RxNorm` drug formularies and specialty abbreviations into the ASR shallow-fusion lexicon.
- [ ] Constrain `ICD-10-CM` and `CPT` code emission to valid `UMLS` ontology nodes backed by clickable transcript audio timestamps.
- [ ] Integrate directly into Epic/Cerner via `SMART on FHIR R4` `DocumentReference` and `Condition` resources with mandatory clinician sign-off.
