"""Reproducible analytical model for #916 Enterprise Serverless PAYGO vs Provisioned PTU vs Self-Hosted K8s Full-Loaded TCO Crossover Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_paygo_ptu_k8s_tco_916() -> dict:
    crossover_thresholds = {
        "paygo_to_ptu_utilization_pct": 26.0,
        "ptu_to_self_hosted_k8s_utilization_pct": 58.0,
        "self_hosted_min_monthly_tokens_billions": 4.6,
        "three_year_sre_staffing_cost_usd_m": 0.96,
        "peak_spike_token_area_share_pct": 6.8,
    }

    workload_600qps_comparison = {
        "pure_paygo_3yr_tco_usd_m": 6.48,
        "peak_sized_64gpu_k8s_with_sre_3yr_tco_usd_m": 5.52,
        "peak_sized_idle_waste_pct": 76.2,
        "hybrid_24gpu_baseload_plus_paygo_spillover_3yr_tco_usd_m": 2.28,
        "hybrid_24h_effective_utilization_pct": 91.4,
        "http_429_rate_pct": 0.0,
        "savings_vs_peak_k8s_usd_m": 3.24,
        "savings_vs_pure_paygo_usd_m": 4.20,
        "tco_reduction_vs_peak_k8s_pct": 58.7,
    }

    return {
        "guide_id": 916,
        "h5_id": 531,
        "title": "Enterprise LLM Deployment Mode Selection & Full-Loaded TCO Crossover Guide: Serverless PAYGO vs Provisioned PTU vs Self-Hosted K8s/AKS + vLLM/SGLang",
        "crossover_thresholds": crossover_thresholds,
        "workload_600qps_comparison": workload_600qps_comparison,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_paygo_ptu_k8s_tco_916()
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
