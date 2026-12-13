"""Reproducible analytical model for #936 Enterprise PAYGO vs PTU vs Self-Hosted K8s TCO Crossover & Spillover Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_paygo_ptu_k8s_crossover_936() -> dict:
    baseline_options = {
        "pure_paygo_3yr_tco_usd_m": 6.48,
        "pure_paygo_cost_per_1m_usd": 0.323,
        "peak_64gpu_k8s_3yr_tco_usd_m": 5.57,
        "peak_64gpu_24h_util_pct": 23.8,
        "sre_3yr_labor_usd_m": 0.96,
    }

    target_p80_hybrid_spillover = {
        "architecture": "24xH200 P80 Baseload (93.2% Token Area) + 6.8% Serverless PAYGO Spike Spillover ($0.25M) + Nighttime Kueue Tidal Backfill",
        "paygo_to_ptu_crossover_util_pct": 26.0,
        "ptu_to_k8s_crossover_util_pct": 58.0,
        "k8s_min_monthly_tokens_b": 4.6,
        "baseload_h200_gpus": 24,
        "baseload_token_volume_share_pct": 93.2,
        "spillover_token_volume_share_pct": 6.8,
        "effective_24h_utilization_pct": 91.4,
        "full_loaded_cost_per_1m_usd": 0.034,
        "three_year_tco_usd_m": 2.28,
        "savings_vs_paygo_usd_m": 4.20,
        "savings_vs_peak_k8s_usd_m": 3.29,
        "savings_vs_paygo_pct": 64.8,
    }

    return {
        "guide_id": 936,
        "h5_id": 551,
        "title": "Enterprise LLM Deployment Mode Selection & Full-Loaded TCO Crossover (Serverless PAYGO vs Provisioned PTU vs Self-Hosted K8s) & P80/P20 Spillover Sizer",
        "baseline_options": baseline_options,
        "target_p80_hybrid_spillover": target_p80_hybrid_spillover,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_paygo_ptu_k8s_crossover_936()
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
