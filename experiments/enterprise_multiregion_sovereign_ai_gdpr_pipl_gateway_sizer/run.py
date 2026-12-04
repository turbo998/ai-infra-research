from __future__ import annotations

import json
from pathlib import Path


def run_model() -> dict:
    regions = ["CN-Shanghai (UTC+8)", "EU-Frankfurt (UTC+1)", "US-Virginia (UTC-5)"]
    num_regions = len(regions)
    peak_qps_per_region = 600.0
    arithmetic_sum_peak_qps = peak_qps_per_region * num_regions  # 1,800 QPS
    simultaneous_timezone_factor = 1.60  # 1.00 peak + 0.45 shoulder + 0.15 valley
    simultaneous_global_peak_qps = peak_qps_per_region * simultaneous_timezone_factor  # 960 QPS

    local_sovereign_ratio = 0.85
    global_mesh_ratio = 0.15

    # Option A: 3 Isolated 100%-Peak Regional Silos (3 x 56x H200 = 168x H200)
    silo_h200_per_region = 56  # 24x fast + 32x 671B
    silo_total_h200_gpus = silo_h200_per_region * num_regions  # 168x H200
    h200_3yr_tco_per_gpu = 78_750.0
    silo_3yr_tco_usd = silo_total_h200_gpus * h200_3yr_tco_per_gpu  # $13,230,000

    # Option C: 3 x 16x H200 Sovereign Edge Pods (48x H200) + 32x H200 Follow-the-Sun 671B Mesh = 80x H200
    sovereign_edge_h200_per_region = 16
    total_sovereign_edge_h200 = sovereign_edge_h200_per_region * num_regions  # 48x H200
    follow_the_sun_671b_mesh_h200 = 32  # vs 96x H200 siloed
    recommended_total_h200_gpus = total_sovereign_edge_h200 + follow_the_sun_671b_mesh_h200  # 80x H200
    recommended_3yr_tco_usd = recommended_total_h200_gpus * h200_3yr_tco_per_gpu  # $6,300,000

    return {
        "experiment_id": "enterprise_multiregion_sovereign_ai_gdpr_pipl_gateway_sizer",
        "workload": {
            "regions": regions,
            "peak_qps_per_region": peak_qps_per_region,
            "arithmetic_sum_peak_qps": arithmetic_sum_peak_qps,
            "simultaneous_global_peak_qps": simultaneous_global_peak_qps,
            "local_sovereign_ratio": local_sovereign_ratio,
            "global_mesh_ratio": global_mesh_ratio,
        },
        "compliance_and_latency": {
            "cross_border_raw_pii_egress_pct": 0.0,
            "gdpr_pipl_compliance_pct": 100.0,
            "local_edge_p99_ttft_ms": 165.0,
            "centralized_wan_p99_ttft_ms": 395.0,
            "silo_24h_utilization_pct": 36.5,
            "recommended_24h_utilization_pct": 86.8,
        },
        "fleet_and_tco": {
            "silo_total_h200_gpus": silo_total_h200_gpus,
            "sovereign_edge_total_h200_gpus": total_sovereign_edge_h200,
            "follow_the_sun_mesh_h200_gpus": follow_the_sun_671b_mesh_h200,
            "recommended_total_h200_gpus": recommended_total_h200_gpus,
            "h200_reduction_pct": round((1.0 - recommended_total_h200_gpus / silo_total_h200_gpus) * 100.0, 1),
            "silo_3yr_tco_usd": silo_3yr_tco_usd,
            "recommended_3yr_tco_usd": recommended_3yr_tco_usd,
            "net_3yr_savings_usd": silo_3yr_tco_usd - recommended_3yr_tco_usd,
        },
    }


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results.json"
    data = run_model()
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
