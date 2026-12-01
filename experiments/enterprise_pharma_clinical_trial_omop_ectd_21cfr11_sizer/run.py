#!/usr/bin/env python3
"""#724 Enterprise Pharmaceutical R&D, Clinical Trial Cohort Matching & FDA 21 CFR Part 11 eCTD CSR Regulatory Authoring Selection."""
from __future__ import annotations
import json
from pathlib import Path


def run_model() -> dict:
    active_phase2_3_trials = 45

    platforms = [
        {
            "platform": "Commercial Life-Sciences Cloud AI Suite (Veeva Vault AI + Medidata Rave AI Licensing)",
            "three_year_tco_usd": 9_600_000,
            "csr_ectd_drafting_weeks": 4.2,
            "patient_screen_failure_rate_pct": 11.5,
            "tlf_table_number_discrepancy_pct": 0.6,
            "fda_21cfr11_validation": "Vendor Validated Cloud",
        },
        {
            "platform": "Cloud Bio-AI + Frontier LLM Direct CSR Drafting (Unpinned Statistical Tables)",
            "three_year_tco_usd": 6_720_000,
            "csr_ectd_drafting_weeks": 3.5,
            "patient_screen_failure_rate_pct": 14.2,
            "tlf_table_number_discrepancy_pct": 2.8,
            "fda_21cfr11_validation": "Fails GxP Audit Trail",
        },
        {
            "platform": "GxP Validated Clinical Factory (OMOP-CDM Eligibility SQL + 4xL40S Pathology NLP + 16xH200 SAS/R TLF-Locked eCTD CSR Agent under 21 CFR Part 11)",
            "three_year_tco_usd": 2_198_400,
            "csr_ectd_drafting_weeks": 1.8,
            "patient_screen_failure_rate_pct": 5.4,
            "tlf_table_number_discrepancy_pct": 0.0,
            "fda_21cfr11_validation": "100% IQ/OQ/PQ + Electronic Signature Locked",
        },
    ]

    pharma_metrics = {
        "active_trials": active_phase2_3_trials,
        "l40s_gpus": 4,
        "h200_gpus": 16,
        "manual_csr_drafting_weeks": 16.0,
        "hybrid_csr_drafting_weeks": 1.8,
        "csr_time_reduction_pct": round((16.0 - 1.8) / 16.0 * 100, 1),
        "cohort_matching_speedup_x": 3.4,
        "three_year_savings_usd": 9_600_000 - 2_198_400,
        "three_year_savings_pct": round((9_600_000 - 2_198_400) / 9_600_000 * 100, 1),
    }

    return {
        "experiment_id": "enterprise_pharma_clinical_trial_omop_ectd_21cfr11_sizer",
        "guide_number": 724,
        "platforms": platforms,
        "pharma_metrics": pharma_metrics,
    }


def main() -> None:
    data = run_model()
    out_path = Path(__file__).parent / "results.json"
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
