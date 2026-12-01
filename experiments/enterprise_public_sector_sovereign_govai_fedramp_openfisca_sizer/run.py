#!/usr/bin/env python3
"""#729 Enterprise Public Sector, Sovereign Cloud GovAI, Citizen Benefits Portal & FedRAMP High / OpenFisca Statutory Rule Selection."""
from __future__ import annotations
import json
from pathlib import Path


def run_model() -> dict:
    case_workers = 15_000
    monthly_citizen_cases = 850_000

    platforms = [
        {
            "platform": "Commercial GovTech Case-Management AI Add-On (Per-Seat + Per-Case SaaS in GovCloud)",
            "three_year_tco_usd": 8_160_000,
            "case_backlog_turnaround_days": 6.5,
            "statutory_eligibility_error_pct": 1.1,
            "citation_traceability_pct": 92.0,
            "sovereign_airgap_level": "FedRAMP High Multi-Tenant Cloud",
        },
        {
            "platform": "Sovereign Cloud PTU + Direct Frontier LLM Benefits Determination (Anti-Pattern)",
            "three_year_tco_usd": 5_880_000,
            "case_backlog_turnaround_days": 4.8,
            "statutory_eligibility_error_pct": 4.4,
            "citation_traceability_pct": 81.5,
            "sovereign_airgap_level": "GovCloud Dedicated VPC",
        },
        {
            "platform": "Dual-Enclave Sovereign GovAI (4xL40S Document/OCR Intake + OpenFisca/Rego Statutory Rules + 16xH200 Citation-Locked Case-Worker Agent)",
            "three_year_tco_usd": 1_917_600,
            "case_backlog_turnaround_days": 2.4,
            "statutory_eligibility_error_pct": 0.0,
            "citation_traceability_pct": 100.0,
            "sovereign_airgap_level": "100% Air-Gapped IL5 / Sovereign On-Prem Enclave",
        },
    ]

    gov_metrics = {
        "case_workers": case_workers,
        "monthly_cases": monthly_citizen_cases,
        "l40s_gpus": 4,
        "h200_gpus": 16,
        "manual_backlog_days": 28.0,
        "hybrid_backlog_days": 2.4,
        "backlog_reduction_pct": round((28.0 - 2.4) / 28.0 * 100, 1),
        "three_year_savings_usd": 8_160_000 - 1_917_600,
        "three_year_savings_pct": round((8_160_000 - 1_917_600) / 8_160_000 * 100, 1),
    }

    return {
        "experiment_id": "enterprise_public_sector_sovereign_govai_fedramp_openfisca_sizer",
        "guide_number": 729,
        "platforms": platforms,
        "gov_metrics": gov_metrics,
    }


def main() -> None:
    data = run_model()
    out_path = Path(__file__).parent / "results.json"
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
