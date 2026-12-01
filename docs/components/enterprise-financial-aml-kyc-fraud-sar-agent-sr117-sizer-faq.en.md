# Enterprise Financial AML/KYC Investigation & Real-Time Fraud SAR Narrative Agent Selection (`Vertical AML SaaS` vs `Cloud Sovereign PTU` vs `Dual-Path <7.8ms GBDT + Air-Gapped 12×H200 SAR Agent`) under `SR 11-7`

> **Navigation**: [中文版](./enterprise-financial-aml-kyc-fraud-sar-agent-sr117-sizer-faq.md) · [Interactive H5 Lab](../h5/financial-aml-kyc-fraud-sar-agent-sr117-sizer-lab.html) · [HTML Interactive Sizer](../reports/enterprise-financial-aml-kyc-fraud-sar-agent-sr117-sizer.html) · [7-Card 4:5 Benchmark Deck](../reports/enterprise-financial-aml-kyc-fraud-sar-agent-sr117-sizer-cards.html) · [Reproducible Model](../../experiments/enterprise_financial_aml_kyc_fraud_sar_agent_sr117_sizer/run.py)

![Enterprise Financial AML/KYC & Real-Time Fraud SAR Agent Summary](../../assets/svg/enterprise-financial-aml-kyc-fraud-sar-agent-sr117-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (3-Minute Read)

| Dimension | Legacy Vertical AML Suite + GenAI Add-On | Cloud Sovereign Financial AI + PTU | **Dual-Path (`Path A <7.8ms 4×L40S GBDT` + `Path B Air-Gapped 12×H200 SAR Agent`)** |
| :--- | :--- | :--- | :--- |
| **3-Year TCO (`10,000 TPS` Scoring + `120K` Alerts/Mo)** | `$8.28M` | `$5.64M` | **`$2.14M` (Saves `$6.14M` / `-74.2%`)** |
| **Synchronous Payment Scoring (`P99`, SLA `<15ms`)** | `14.2 ms` | `19.8 ms` (Violates SLA) | **`7.8 ms` (In-memory graph + `4× L40S` GBDT/GNN)** |
| **False-Positive Alert Reduction** | `-42.0%` | `-58.5%` | **`-76.4%` (2-hop mule-ring graph features)** |
| **Analyst SAR Review & Filing Time per Case** | `18.5 min` | `11.2 min` | **`5.5 min` (`-86.9%` vs `42.0 min` manual)** |
| **Ungrounded Transaction Citation Rate** | `1.4%` | `0.9%` | **`0.0%` (Deterministic `[TXN_ID]` SQL verifier)** |
| **`SR 11-7` / `EU AI Act` Model Governance** | Black-box vendor weights | Cloud version drift risk | **`100%` Pinned `SHA-256` weights + WORM lineage** |

**Architect's Verdict**:
Never place an LLM inside the synchronous `<15 ms` payment authorization loop, and never allow unconstrained free-text generation in regulatory Suspicious Activity Reports (`SAR`). Deploy a **Dual-Path Architecture**:
- **Path A (Synchronous Inline Scoring, `10,000 TPS`, `7.8 ms P99`)**: `4× L40S` running `GBDT + 2-Hop GNN` with deterministic `SHAP` reason codes (`-76.4%` false positives);
- **Path B (Asynchronous Air-Gapped Investigation & SAR Narrative, `120K` alerts/mo)**: **`12× H200`** (`70B-FP8` with pinned `SHA-256` weights) assembling KYC dossiers, sanctions hits, and wire subgraphs with mandatory `[TXN_ID]` primary-key verification (`0.0%` ungrounded citations), cutting analyst review time from `42 min` to **`5.5 min/case` (`-86.9%`)** and saving **`$6.14M` (`-74.2%`)** over 3 years.

---

## 2. Production Landing Checklist
- [ ] Strictly isolate synchronous payment authorization (`<15ms` Path A) from asynchronous LLM dossier synthesis (`Path B`).
- [ ] Enforce deterministic `[TXN_ID]` foreign-key verification against the case ledger before rendering any SAR narrative to compliance analysts.
- [ ] Archive `(model_sha256, prompt_version, feature_snapshot_hash, shap_values)` in WORM storage for `SR 11-7` model risk audits.
