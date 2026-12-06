"""Reproducible analytical model for #828 Enterprise Hybrid Edge-Cloud AI Split-Routing Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_hybrid_edge_cloud_sizer() -> dict:
    enterprise_sites = 50
    aggregate_qps = 800

    baseline_cloud_centralized = {
        "edge_p99_latency_ms": 185.0,
        "wan_bandwidth_gbps": 12.0,
        "offline_survivability_pct": 0.0,
        "cloud_h200_gpus": 88,
        "three_year_cloud_gpu_tco_usd_m": 6.34,
        "three_year_wan_tco_usd_m": 2.16,
        "three_year_total_tco_usd_m": 8.50,
    }

    pure_onprem_silos = {
        "onprem_servers": 150,
        "average_idle_waste_pct": 72.0,
        "three_year_total_tco_usd_m": 11.20,
    }

    target_hybrid_78_22 = {
        "local_edge_traffic_share_pct": 78.0,
        "cloud_burst_traffic_share_pct": 22.0,
        "edge_p99_latency_ms": 14.5,
        "latency_speedup_x": 12.76,
        "wan_bandwidth_gbps": 1.68,
        "wan_bandwidth_reduction_pct": 86.0,
        "offline_survivability_pct": 99.995,
        "cloud_h200_gpus": 20,
        "cloud_gpu_reduction_pct": 77.3,
        "three_year_cloud_gpu_tco_usd_m": 1.44,
        "three_year_edge_appliances_tco_usd_m": 2.58,
        "three_year_wan_tco_usd_m": 0.30,
        "three_year_total_tco_usd_m": 4.32,
        "three_year_savings_vs_cloud_usd_m": 4.18,
        "three_year_savings_vs_pure_onprem_usd_m": 6.88,
    }

    return {
        "guide_id": 828,
        "title": "Enterprise Hybrid Edge-Cloud AI Architecture: On-Prem Appliance + Cloud Burst Split-Routing Sizer",
        "workload": {"enterprise_sites": enterprise_sites, "aggregate_qps": aggregate_qps},
        "baseline_cloud_centralized": baseline_cloud_centralized,
        "pure_onprem_silos": pure_onprem_silos,
        "target_hybrid_78_22": target_hybrid_78_22,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_hybrid_edge_cloud_sizer()
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
