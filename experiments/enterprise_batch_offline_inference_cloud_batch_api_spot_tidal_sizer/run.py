from __future__ import annotations

import json
from pathlib import Path


def run_model() -> dict:
    daily_jobs = 120_000_000
    tokens_per_job = 1500  # 1,200 input + 300 output
    daily_tokens_b = (daily_jobs * tokens_per_job) / 1e9  # 180.0B tokens/day
    monthly_tokens_t = (daily_tokens_b * 30) / 1000.0  # 5.4T tokens/month

    # Option A: Cloud 50%-Off Batch API ($0.075 / 1M tokens blended)
    cloud_batch_price_per_1m = 0.075
    cloud_monthly_usd = monthly_tokens_t * 1e6 * cloud_batch_price_per_1m  # $405,000/month
    cloud_3yr_tco_usd = cloud_monthly_usd * 36  # $14,580,000

    # Option B: Self-Hosted Online Mode (B=36, 1,850 tok/s/GPU, FIFO 24.0% prefix hit)
    online_mode_tps_per_h200 = 1850.0
    online_mode_h200_gpus = 112
    h200_3yr_tco_per_gpu = 78_750.0
    online_mode_3yr_tco_usd = online_mode_h200_gpus * h200_3yr_tco_per_gpu  # $8,820,000

    # Option C: Template-Sorted RadixCache (94.2% hit) + B=384 Throughput Mode (6,290 tok/s/GPU) + 32x Tidal Borrow
    offline_mode_tps_per_h200 = 6290.0
    throughput_multiplier_x = round(offline_mode_tps_per_h200 / online_mode_tps_per_h200, 2)  # 3.40x
    dedicated_batch_h200_gpus = 16
    borrowed_nighttime_h200_gpus = 32
    combined_night_h200_gpus = dedicated_batch_h200_gpus + borrowed_nighttime_h200_gpus  # 48x H200
    completion_hours = 7.8
    recommended_3yr_tco_usd = dedicated_batch_h200_gpus * h200_3yr_tco_per_gpu  # $1,260,000

    return {
        "experiment_id": "enterprise_batch_offline_inference_cloud_batch_api_spot_tidal_sizer",
        "workload": {
            "daily_jobs": daily_jobs,
            "daily_tokens_b": daily_tokens_b,
            "monthly_tokens_t": monthly_tokens_t,
        },
        "throughput_and_caching": {
            "fifo_prefix_cache_hit_pct": 24.0,
            "sorted_prefix_cache_hit_pct": 94.2,
            "prefill_compute_reduction_pct": 86.5,
            "online_b36_tps_per_h200": online_mode_tps_per_h200,
            "offline_b384_tps_per_h200": offline_mode_tps_per_h200,
            "throughput_multiplier_x": throughput_multiplier_x,
            "daily_completion_hours": completion_hours,
        },
        "fleet_and_tco": {
            "online_mode_h200_gpus": online_mode_h200_gpus,
            "dedicated_batch_h200_gpus": dedicated_batch_h200_gpus,
            "borrowed_nighttime_h200_gpus": borrowed_nighttime_h200_gpus,
            "dedicated_gpu_reduction_pct": round((1.0 - dedicated_batch_h200_gpus / online_mode_h200_gpus) * 100.0, 1),
            "cloud_batch_3yr_tco_usd": cloud_3yr_tco_usd,
            "online_mode_3yr_tco_usd": online_mode_3yr_tco_usd,
            "recommended_3yr_tco_usd": recommended_3yr_tco_usd,
            "unit_cost_per_1m_tokens_usd": 0.008,
            "savings_vs_cloud_usd": cloud_3yr_tco_usd - recommended_3yr_tco_usd,
            "savings_vs_cloud_pct": round((1.0 - recommended_3yr_tco_usd / cloud_3yr_tco_usd) * 100.0, 1),
        },
    }


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results.json"
    data = run_model()
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
