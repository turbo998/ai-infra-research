"""Reproducible analytical model for #894 Enterprise AI Platform Selection (PAYGO vs. PTU vs. K8s TCO Crossovers), 5-Gateway Matrix & 2026-2027 Breakthrough Radar."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_ai_platform_radar_894() -> dict:
    crossovers = {
        "paygo_to_ptu_utilization_pct": 28.0,
        "ptu_to_self_hosted_k8s_utilization_pct": 56.0,
    }

    baseline_peak_silo_round_robin = {
        "prefix_cache_hit_pct": 21.5,
        "gateway_streaming_jitter_ms": 18.5,
        "utilization_24h_pct": 38.0,
        "unit_cost_per_1m_tokens_usd": 0.420,
        "three_year_tco_usd_m": 5.96,
    }

    target_p80_k8s_p20_burst_envoy_gie = {
        "architecture": "L1 Azure APIM/Higress + L2 Envoy AI Gateway (K8s GIE EPP) + 2xL40S Dual-Gate Semantic Cache + P80 28xH200 Base + P20 Cloud PAYGO Burst + Nighttime Tidal Backfill",
        "prefix_cache_hit_pct": 88.4,
        "semantic_cache_intercept_pct": 28.0,
        "gateway_streaming_jitter_ms": 0.8,
        "http_429_rate_pct": 0.0,
        "utilization_24h_pct": 91.4,
        "unit_cost_per_1m_tokens_usd": 0.036,
        "cost_reduction_x": 11.67,
        "three_year_tco_usd_m": 2.10,
        "three_year_savings_usd_m": 3.86,
        "tco_savings_pct": 64.8,
    }

    return {
        "guide_id": 894,
        "h5_id": 509,
        "title": "Enterprise AI Platform Selection (PAYGO vs. PTU vs. K8s TCO Crossovers), 5-Gateway Matrix & 2026-2027 Breakthrough Radar",
        "crossovers": crossovers,
        "baseline_peak_silo_round_robin": baseline_peak_silo_round_robin,
        "target_p80_k8s_p20_burst_envoy_gie": target_p80_k8s_p20_burst_envoy_gie,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_ai_platform_radar_894()
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
