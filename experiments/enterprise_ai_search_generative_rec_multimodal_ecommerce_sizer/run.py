from __future__ import annotations

import json
import math
from pathlib import Path


def run_model() -> dict:
    search_qps = 2500.0
    daily_images = 500_000
    monthly_images = daily_images * 30  # 15,000,000 images/month

    # Search Ranking: Autoregressive (420ms, 96x H200) vs Single-Forward Logit Scorer (48ms, 8x H200 + 4x L40S)
    autoregressive_rec_p99_ms = 420.0
    single_forward_rec_p99_ms = 48.0
    rec_latency_speedup_x = round(autoregressive_rec_p99_ms / single_forward_rec_p99_ms, 2)  # 8.75x
    naive_rec_h200_gpus = 96
    rec_l40s_gpus = 4
    rec_h200_gpus = math.ceil(search_qps / (395.0 * 0.80))  # 8x H200

    # Multimodal Visual Factory: 28-step BF16 (1.52s, 24x H200) vs 8-step FLUX-FP8 + TeaCache (0.42s, 8x H200)
    bf16_28step_sec_per_img = 1.52
    fp8_8step_teacache_sec_per_img = 0.42
    image_speedup_x = round(bf16_28step_sec_per_img / fp8_8step_teacache_sec_per_img, 2)  # 3.62x
    naive_image_h200_gpus = 24
    flux_fp8_h200_gpus = 8

    total_naive_h200_gpus = naive_rec_h200_gpus + naive_image_h200_gpus  # 120x H200
    total_recommended_h200_gpus = rec_h200_gpus + flux_fp8_h200_gpus  # 16x H200
    h200_reduction_pct = round((1.0 - total_recommended_h200_gpus / total_naive_h200_gpus) * 100.0, 1)  # 86.7%

    # 3-Yr TCO
    cloud_image_3yr_usd = monthly_images * 36 * 0.040  # $21,600,000
    cloud_rec_3yr_usd = 3_600_000.0
    cloud_total_3yr_tco_usd = cloud_image_3yr_usd + cloud_rec_3yr_usd  # $25,200,000
    naive_self_hosted_3yr_usd = total_naive_h200_gpus * 78_750.0  # $9,450,000
    recommended_3yr_tco_usd = total_recommended_h200_gpus * 78_750.0 + rec_l40s_gpus * 16_500.0  # $1,326,000

    return {
        "experiment_id": "enterprise_ai_search_generative_rec_multimodal_ecommerce_sizer",
        "workload": {
            "search_qps": search_qps,
            "daily_images": daily_images,
            "monthly_images": monthly_images,
        },
        "search_and_visual_metrics": {
            "autoregressive_rec_p99_ms": autoregressive_rec_p99_ms,
            "single_forward_rec_p99_ms": single_forward_rec_p99_ms,
            "rec_latency_speedup_x": rec_latency_speedup_x,
            "cvr_lift_pct": 11.8,
            "bf16_28step_sec_per_img": bf16_28step_sec_per_img,
            "fp8_8step_teacache_sec_per_img": fp8_8step_teacache_sec_per_img,
            "image_speedup_x": image_speedup_x,
            "unit_image_cost_usd": 0.0012,
        },
        "fleet_and_tco": {
            "total_naive_h200_gpus": total_naive_h200_gpus,
            "recommended_l40s_gpus": rec_l40s_gpus,
            "recommended_total_h200_gpus": total_recommended_h200_gpus,
            "h200_reduction_pct": h200_reduction_pct,
            "cloud_total_3yr_tco_usd": cloud_total_3yr_tco_usd,
            "naive_self_hosted_3yr_usd": naive_self_hosted_3yr_usd,
            "recommended_3yr_tco_usd": recommended_3yr_tco_usd,
            "savings_vs_cloud_usd": cloud_total_3yr_tco_usd - recommended_3yr_tco_usd,
            "savings_vs_cloud_pct": round((1.0 - recommended_3yr_tco_usd / cloud_total_3yr_tco_usd) * 100.0, 1),
        },
    }


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results.json"
    data = run_model()
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
