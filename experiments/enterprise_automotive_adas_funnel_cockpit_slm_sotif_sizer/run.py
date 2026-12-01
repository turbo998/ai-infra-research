#!/usr/bin/env python3
"""#731 Enterprise Automotive Autonomous Fleet 0.4% Corner-Case Data Funnel, In-Cabin <220ms Cockpit SLM & ISO 21448 (SOTIF) Selection."""
from __future__ import annotations
import json
from pathlib import Path


def run_model() -> dict:
    connected_vehicles = 500_000
    raw_fleet_pb_per_month = 150.0

    platforms = [
        {
            "platform": "Commercial Tier-1 Cockpit Cloud API + High-Volume Cellular ADAS Clip Upload",
            "three_year_tco_usd": 14_400_000,
            "cockpit_voice_p99_ms": 680.0,
            "offline_tunnel_availability_pct": 0.0,
            "uploaded_data_pct": 5.0,
            "auto_label_cost_per_clip_usd": 0.45,
        },
        {
            "platform": "Cloud Hyperscaler Mobility Suite + Managed Labeling + Cloud Voice PTU",
            "three_year_tco_usd": 9_840_000,
            "cockpit_voice_p99_ms": 490.0,
            "offline_tunnel_availability_pct": 0.0,
            "uploaded_data_pct": 2.5,
            "auto_label_cost_per_clip_usd": 0.28,
        },
        {
            "platform": "Edge-Cloud Automotive Architecture (In-Cabin Orin/Thor 7B-INT4 SLM 185ms + 0.4% Shadow-Mode Entropy Funnel + 32xH200 4D Teacher Auto-Labeling)",
            "three_year_tco_usd": 1_958_400,
            "cockpit_voice_p99_ms": 185.0,
            "offline_tunnel_availability_pct": 100.0,
            "uploaded_data_pct": 0.4,
            "auto_label_cost_per_clip_usd": 0.012,
        },
    ]

    auto_metrics = {
        "connected_vehicles": connected_vehicles,
        "raw_fleet_pb_per_month": raw_fleet_pb_per_month,
        "edge_filtered_pb_per_month": round(raw_fleet_pb_per_month * 0.004, 2),
        "bandwidth_reduction_pct": 99.6,
        "cloud_labeling_h200_gpus": 32,
        "three_year_savings_usd": 14_400_000 - 1_958_400,
        "three_year_savings_pct": round((14_400_000 - 1_958_400) / 14_400_000 * 100, 1),
    }

    return {
        "experiment_id": "enterprise_automotive_adas_funnel_cockpit_slm_sotif_sizer",
        "guide_number": 731,
        "platforms": platforms,
        "auto_metrics": auto_metrics,
    }


def main() -> None:
    data = run_model()
    out_path = Path(__file__).parent / "results.json"
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
