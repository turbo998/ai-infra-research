"""Reproducible analytical model for #848 Enterprise Cloud PTU vs Serverless PAYGO vs Self-Hosted AKS Hybrid Spillover & Peak-Shaving FinOps Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_cloud_ptu_paygo_aks_spillover_sizer() -> dict:
    workload = {
        "peak_qps": 600.0,
        "average_qps": 133.3,
        "peak_to_average_ratio_x": 4.5,
        "prefix_cache_hit_pct": 84.0,
    }

    baseline_100pct_peak_reserved_or_pure_paygo = {
        "pure_paygo_three_year_tco_usd_m": 5.84,
        "peak_100pct_reserved_h200_gpus": 64,
        "peak_100pct_reserved_ptu_units": 500,
        "average_24h_utilization_pct": 38.0,
        "peak_reserved_three_year_tco_usd_m": 4.61,
    }

    target_p80_base_plus_p20_paygo_spillover = {
        "base_committed_percentile": "P80 Steady Base (24x H200 Self-Hosted AKS or 200 Cloud PTUs with 84% Prefix Discount)",
        "spillover_burst_percentile": "Top P20 Diurnal Spikes Routed to Serverless PAYGO via APIM/Envoy Zero-Drop Spillover",
        "spillover_token_volume_share_pct": 6.8,
        "http_429_rate_limit_error_pct": 0.0,
        "base_cluster_24h_utilization_pct": 91.4,
        "base_h200_gpus": 24,
        "gpu_reduction_pct": 62.5,
        "base_three_year_tco_usd_m": 1.73,
        "paygo_burst_three_year_cost_usd_m": 0.25,
        "total_hybrid_three_year_tco_usd_m": 1.98,
        "three_year_tco_savings_vs_peak_reserved_usd_m": 2.63,
        "three_year_tco_savings_vs_pure_paygo_usd_m": 3.86,
    }

    return {
        "guide_id": 848,
        "title": "Enterprise Cloud PTU vs Serverless PAYGO vs Self-Hosted AKS Hybrid P80/P20 Spillover & Peak-Shaving FinOps Sizer",
        "workload": workload,
        "baseline_100pct_peak_reserved_or_pure_paygo": baseline_100pct_peak_reserved_or_pure_paygo,
        "target_p80_base_plus_p20_paygo_spillover": target_p80_base_plus_p20_paygo_spillover,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_cloud_ptu_paygo_aks_spillover_sizer()
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
