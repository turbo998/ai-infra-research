from __future__ import annotations

import json
from pathlib import Path


def run_model() -> dict:
    ingress_qps = 1500.0
    semantic_cache_hit_ratio = 0.285
    penetrating_qps = round(ingress_qps * (1.0 - semantic_cache_hit_ratio), 1)  # 1,072.5 QPS

    # Proxy latency jitter & Backend Prefix Cache hit
    python_proxy_p99_jitter_ms = 18.5
    envoy_cpp_p99_jitter_ms = 0.8
    jitter_reduction_pct = round((1.0 - envoy_cpp_p99_jitter_ms / python_proxy_p99_jitter_ms) * 100.0, 1)  # 95.7%

    round_robin_prefix_hit_pct = 56.2
    gie_kv_aware_prefix_hit_pct = 87.6
    prefix_hit_gain_pts = round(gie_kv_aware_prefix_hit_pct - round_robin_prefix_hit_pct, 1)  # +31.4 pts

    # Fleet & 3-Yr TCO
    naive_backend_h200_gpus = 64
    recommended_l40s_gpus = 2
    recommended_backend_h200_gpus = 32
    h200_reduction_pct = round((1.0 - recommended_backend_h200_gpus / naive_backend_h200_gpus) * 100.0, 1)  # 50.0%

    h200_3yr_tco_per_gpu = 78_750.0
    l40s_3yr_tco_per_gpu = 16_500.0
    naive_3yr_tco_usd = naive_backend_h200_gpus * h200_3yr_tco_per_gpu  # $5,040,000
    recommended_3yr_tco_usd = (
        recommended_backend_h200_gpus * h200_3yr_tco_per_gpu + recommended_l40s_gpus * l40s_3yr_tco_per_gpu
    )  # $2,553,000

    return {
        "experiment_id": "enterprise_ai_gateway_apim_litellm_kong_envoy_higress_sizer",
        "workload": {
            "ingress_qps": ingress_qps,
            "semantic_cache_hit_ratio": semantic_cache_hit_ratio,
            "penetrating_qps": penetrating_qps,
        },
        "gateway_efficiency": {
            "python_proxy_p99_jitter_ms": python_proxy_p99_jitter_ms,
            "envoy_cpp_p99_jitter_ms": envoy_cpp_p99_jitter_ms,
            "jitter_reduction_pct": jitter_reduction_pct,
            "semantic_cache_poison_rate_pct": 0.0,
            "round_robin_prefix_hit_pct": round_robin_prefix_hit_pct,
            "gie_kv_aware_prefix_hit_pct": gie_kv_aware_prefix_hit_pct,
            "prefix_hit_gain_pts": prefix_hit_gain_pts,
        },
        "fleet_and_tco": {
            "naive_backend_h200_gpus": naive_backend_h200_gpus,
            "recommended_l40s_gpus": recommended_l40s_gpus,
            "recommended_backend_h200_gpus": recommended_backend_h200_gpus,
            "h200_reduction_pct": h200_reduction_pct,
            "naive_3yr_tco_usd": naive_3yr_tco_usd,
            "recommended_3yr_tco_usd": recommended_3yr_tco_usd,
            "net_3yr_savings_usd": naive_3yr_tco_usd - recommended_3yr_tco_usd,
            "net_3yr_savings_pct": round((1.0 - recommended_3yr_tco_usd / naive_3yr_tco_usd) * 100.0, 1),
        },
    }


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results.json"
    data = run_model()
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
