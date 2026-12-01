# Enterprise Global Logistics, Customs `HS/HTS` Tariff Classification & Multi-Modal Port Rerouting Selection (`WiseTech CargoWise + Customs AI` vs `Cloud VLM+LLM` vs `4×L40S BOL VLM + WCO GRI 1–6 Tariff Tree + 8×H200 Agent`)

> **Navigation**: [中文版](./enterprise-global-logistics-customs-hts-tariff-rerouting-sizer-faq.md) · [Interactive H5 Lab](../h5/global-logistics-customs-hts-tariff-rerouting-sizer-lab.html) · [HTML Interactive Sizer](../reports/enterprise-global-logistics-customs-hts-tariff-rerouting-sizer.html) · [7-Card 4:5 Benchmark Deck](../reports/enterprise-global-logistics-customs-hts-tariff-rerouting-sizer-cards.html) · [Reproducible Model](../../experiments/enterprise_global_logistics_customs_hts_tariff_rerouting_sizer/run.py)

![Enterprise Global Logistics & Customs HTS Tariff Selection Summary](../../assets/svg/enterprise-global-logistics-customs-hts-tariff-rerouting-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (3-Minute Read)

| Dimension | Commercial Freight & Customs AI (`CargoWise` / Per-Filing SaaS) | Cloud VLM + LLM Direct HS Classification | **Neuro-Symbolic Customs & Freight (`4×L40S BOL VLM + WCO GRI Tree + 8×H200 Agent`)** |
| :--- | :--- | :--- | :--- |
| **3-Year TCO (`600,000` Customs Filings/Mo · `140` Countries)** | `$7.92M` | `$5.40M` (Customs penalty risk) | **`$1.74M` (Saves `$6.18M` / `-78.0%`)** |
| **10-Digit `HTS / HS` Tariff Classification Accuracy** | `91.5%` | `86.2%` (Hallucinates subheadings) | **`98.9%` (`WCO GRI 1–6` tree + `CROSS` rulings)** |
| **Customs Inspection Hold Rate (Lower is better)** | `2.40%` | `4.60%` | **`0.38%` (`-84.2%` vs commercial baseline)** |
| **OFAC / Denied-Party Screening False Negative Rate** | `0.10%` | `0.80%` | **`0.00%` (Deterministic phonetic/UBO graph)** |
| **Container Demurrage & Detention Fee Reduction** | `-18.0%` | `-12.5%` | **`-42.5%` (`AIS` ETA + drayage free-time solver)** |

**Architect's Verdict**:
Never allow an unconstrained LLM to guess 10-digit national `HTS / TARIC` customs tariff codes from free text (`13.8%` misclassification rate and `4.60%` customs holds). Deploy a **Neuro-Symbolic Customs & Freight Engine**: `4× L40S` (`BOL` / Commercial Invoice / Packing List VLM + deterministic net/gross weight consistency check) → **`8× H200`** traversing the **WCO `GRI 1–6` hierarchy (`Chapter → Heading → HS-6 → Active National 10-Digit Trie`)** grounded on binding `CBP CROSS` rulings (`98.9%` accuracy, `0.38%` hold rate) + `AIS` vessel-delay demurrage optimizer (`-42.5%` detention fees), saving **`$6.18M` (`-78.0%`)** over 3 years.

---

## 2. Production Landing Checklist
- [ ] Constrain 10-digit `HTS` emission via `xgrammar` to the destination country's active tariff schedule effective on the date of entry.
- [ ] Gate customs EDI submission behind deterministic `Net Weight <= Gross Weight` and `BOL Packages == Packing List Sum` checks.
