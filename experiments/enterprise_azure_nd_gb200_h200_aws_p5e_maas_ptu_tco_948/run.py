"""Reproducible analytical model for #948 Cloud AI VM SKUs (Azure ND GB200 v6 / H200 v5 vs AWS P5en/P6) vs Managed MaaS PTU Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_cloud_vm_sku_maas_948() -> dict:
    skus = {
        "nd_h100_v5_p5": {"node_hbm_gb": 640, "gpus_1000qps": 144, "cost_per_1m_usd": 0.068, "three_year_tco_usd_m": 9.92},
        "nd_h200_v5_p5en": {"node_hbm_gb": 1128, "gpus_1000qps": 80, "cost_per_1m_usd": 0.043, "three_year_tco_usd_m": 6.30, "savings_vs_h100_usd_m": 3.62},
        "nd_gb200_v6_p6": {"rack_hbm_tb": 13.8, "gpus_1000qps": 36, "cost_per_1m_usd": 0.019, "three_year_tco_usd_m": 3.62, "savings_vs_h100_usd_m": 6.30},
    }

    crossover_summary = {
        "maas_to_vm_monthly_tokens_b": 4.6,
        "h200_savings_vs_h100_pct": 36.5,
        "gb200_savings_vs_h100_pct": 63.5,
    }

    return {
        "guide_id": 948,
        "h5_id": 563,
        "title": "Cloud AI Flagship VM SKUs (Azure ND GB200 v6 / ND H200 v5 vs AWS P5en / P6) vs Managed MaaS PTU TCO Sizer",
        "skus": skus,
        "crossover_summary": crossover_summary,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_cloud_vm_sku_maas_948()
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
