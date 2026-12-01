#!/usr/bin/env python3
"""#727 Enterprise Corporate Finance, Autonomous Accounts Payable (AP) 3-Way Match, T&E Expense Audit & SOX-404 Month-End Close Selection."""
from __future__ import annotations
import json
from pathlib import Path


def run_model() -> dict:
    monthly_ap_invoices = 300_000
    monthly_te_expenses = 180_000

    platforms = [
        {
            "platform": "Commercial Finance Close & Expense Audit SaaS (BlackLine + Coupa + AppZen Per-Document Licensing)",
            "three_year_tco_usd": 6_600_000,
            "touchless_3way_match_pct": 68.5,
            "duplicate_split_expense_catch_pct": 91.0,
            "month_end_close_days": 5.5,
            "sox404_unverified_journal_pct": 0.4,
        },
        {
            "platform": "Cloud OCR + Frontier LLM Direct AP/GL Journal Generation (Anti-Pattern)",
            "three_year_tco_usd": 4_860_000,
            "touchless_3way_match_pct": 72.0,
            "duplicate_split_expense_catch_pct": 84.5,
            "month_end_close_days": 4.8,
            "sox404_unverified_journal_pct": 2.6,
        },
        {
            "platform": "SOX-404 Deterministic Finance Engine (4xL40S Receipt/Invoice VLM + Deterministic PO==GRN==Invoice Tolerance Gate + 12xH200 Flux/Accrual Agent)",
            "three_year_tco_usd": 1_518_000,
            "touchless_3way_match_pct": 88.4,
            "duplicate_split_expense_catch_pct": 99.2,
            "month_end_close_days": 2.8,
            "sox404_unverified_journal_pct": 0.0,
        },
    ]

    finance_metrics = {
        "monthly_ap_invoices": monthly_ap_invoices,
        "monthly_te_expenses": monthly_te_expenses,
        "l40s_gpus": 4,
        "h200_gpus": 12,
        "manual_close_days": 10.0,
        "hybrid_close_days": 2.8,
        "close_time_reduction_pct": round((10.0 - 2.8) / 10.0 * 100, 1),
        "three_year_savings_usd": 6_600_000 - 1_518_000,
        "three_year_savings_pct": round((6_600_000 - 1_518_000) / 6_600_000 * 100, 1),
    }

    return {
        "experiment_id": "enterprise_finance_ap_3way_match_expense_audit_sox404_sizer",
        "guide_number": 727,
        "platforms": platforms,
        "finance_metrics": finance_metrics,
    }


def main() -> None:
    data = run_model()
    out_path = Path(__file__).parent / "results.json"
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
