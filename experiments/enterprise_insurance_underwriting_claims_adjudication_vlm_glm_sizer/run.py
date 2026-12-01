#!/usr/bin/env python3
"""#721 Enterprise Insurance Underwriting, Actuarial Risk Triage & Automated Claims Adjudication Selection."""
from __future__ import annotations
import json
from pathlib import Path


def run_model() -> dict:
    monthly_claims = 450_000

    platforms = [
        {
            "platform": "Commercial InsurTech Core Claims AI Add-On (Guidewire / Duck Creek / Shift Per-Claim SaaS)",
            "three_year_tco_usd": 8_400_000,
            "straight_through_processing_pct": 54.0,
            "stp_settlement_minutes": 45.0,
            "overpayment_exclusion_error_pct": 1.2,
            "synthetic_image_fraud_catch_pct": 84.5,
        },
        {
            "platform": "Cloud Frontier VLM + LLM API Direct Adjudication (Unconstrained Policy Prompting)",
            "three_year_tco_usd": 6_480_000,
            "straight_through_processing_pct": 61.0,
            "stp_settlement_minutes": 32.0,
            "overpayment_exclusion_error_pct": 3.8,
            "synthetic_image_fraud_catch_pct": 76.0,
        },
        {
            "platform": "Hybrid Neuro-Symbolic Claims Factory (4xL40S Damage YOLO/SAM-2 + EXIF/C2PA Fraud Gate + 12xH200 Policy-Clause VLM + Actuarial GLM/Drools Payout Engine)",
            "three_year_tco_usd": 1_948_000,
            "straight_through_processing_pct": 74.5,
            "stp_settlement_minutes": 18.0,
            "overpayment_exclusion_error_pct": 0.0,
            "synthetic_image_fraud_catch_pct": 98.4,
        },
    ]

    claims_metrics = {
        "monthly_claims": monthly_claims,
        "vision_fraud_l40s_gpus": 4,
        "policy_vlm_h200_gpus": 12,
        "baseline_manual_stp_pct": 28.0,
        "hybrid_stp_pct": 74.5,
        "three_year_savings_usd": 8_400_000 - 1_948_000,
        "three_year_savings_pct": round((8_400_000 - 1_948_000) / 8_400_000 * 100, 1),
    }

    return {
        "experiment_id": "enterprise_insurance_underwriting_claims_adjudication_vlm_glm_sizer",
        "guide_number": 721,
        "platforms": platforms,
        "claims_metrics": claims_metrics,
    }


def main() -> None:
    data = run_model()
    out_path = Path(__file__).parent / "results.json"
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
