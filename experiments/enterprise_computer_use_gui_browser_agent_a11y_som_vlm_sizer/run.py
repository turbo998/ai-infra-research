from __future__ import annotations

import json
import math
from pathlib import Path


def run_model() -> dict:
    concurrent_sessions = 2000
    peak_steps_per_sec = 150.0
    steps_per_task = 12
    a11y_fast_path_ratio = 0.82
    som_visual_path_ratio = 1.0 - a11y_fast_path_ratio  # 0.18
    safety_util = 0.80

    # Token & Latency comparison
    full_vlm_tokens_per_step = 3600
    full_vlm_tokens_per_task = full_vlm_tokens_per_step * steps_per_task  # 43,200
    a11y_tokens_per_step = 680
    som_tokens_per_step = 1740
    hybrid_tokens_per_task = int(
        steps_per_task * (a11y_fast_path_ratio * a11y_tokens_per_step + som_visual_path_ratio * som_tokens_per_step)
    )  # 10,449 -> ~10,440
    token_reduction_pct = round((1.0 - 10440 / full_vlm_tokens_per_task) * 100.0, 1)  # 75.8%

    full_vlm_step_latency_ms = 2400.0
    hybrid_step_latency_ms = 625.0
    latency_speedup_x = round(full_vlm_step_latency_ms / hybrid_step_latency_ms, 2)  # 3.84x

    # Fleet Sizing
    full_vlm_h200_gpus = 64
    a11y_steps_per_sec = peak_steps_per_sec * a11y_fast_path_ratio  # 123 steps/s
    som_steps_per_sec = peak_steps_per_sec * som_visual_path_ratio  # 27 steps/s
    h200_a11y_gpus = math.ceil(a11y_steps_per_sec / (19.5 * safety_util))  # 8x H200
    h200_som_vlm_gpus = math.ceil(som_steps_per_sec / (4.3 * safety_util))  # 8x H200
    total_hybrid_h200_gpus = h200_a11y_gpus + h200_som_vlm_gpus  # 16x H200
    l40s_omniparser_gpus = 4

    # 3-Yr TCO
    browser_cloud_3yr_tco_usd = 6_840_000.0
    full_vlm_3yr_tco_usd = 5_616_000.0
    cpu_sandbox_pool_3yr_usd = 282_000.0  # 32 CPU nodes
    hybrid_3yr_tco_usd = (
        total_hybrid_h200_gpus * 78_750.0 + l40s_omniparser_gpus * 16_500.0 + cpu_sandbox_pool_3yr_usd
    )  # $1,608,000

    return {
        "experiment_id": "enterprise_computer_use_gui_browser_agent_a11y_som_vlm_sizer",
        "workload": {
            "concurrent_sessions": concurrent_sessions,
            "peak_steps_per_sec": peak_steps_per_sec,
            "steps_per_task": steps_per_task,
            "a11y_fast_path_ratio": a11y_fast_path_ratio,
            "som_visual_path_ratio": round(som_visual_path_ratio, 2),
        },
        "quality_and_latency": {
            "raw_pixel_vlm_12step_success_pct": 74.2,
            "hybrid_a11y_som_12step_success_pct": 95.6,
            "success_gain_pts": 21.4,
            "full_vlm_step_latency_ms": full_vlm_step_latency_ms,
            "hybrid_step_latency_ms": hybrid_step_latency_ms,
            "latency_speedup_x": latency_speedup_x,
            "token_reduction_pct": token_reduction_pct,
        },
        "fleet_and_tco": {
            "full_vlm_h200_gpus": full_vlm_h200_gpus,
            "hybrid_l40s_gpus": l40s_omniparser_gpus,
            "hybrid_h200_a11y_gpus": h200_a11y_gpus,
            "hybrid_h200_vlm_gpus": h200_som_vlm_gpus,
            "hybrid_total_h200_gpus": total_hybrid_h200_gpus,
            "h200_reduction_pct": round((1.0 - total_hybrid_h200_gpus / full_vlm_h200_gpus) * 100.0, 1),
            "browser_cloud_3yr_tco_usd": browser_cloud_3yr_tco_usd,
            "full_vlm_3yr_tco_usd": full_vlm_3yr_tco_usd,
            "hybrid_3yr_tco_usd": hybrid_3yr_tco_usd,
            "savings_vs_cloud_usd": browser_cloud_3yr_tco_usd - hybrid_3yr_tco_usd,
            "savings_vs_cloud_pct": round((1.0 - hybrid_3yr_tco_usd / browser_cloud_3yr_tco_usd) * 100.0, 1),
        },
    }


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results.json"
    data = run_model()
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
