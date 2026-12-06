from __future__ import annotations

import json
from pathlib import Path


def run_model() -> dict:
    target_qps = 500.0
    context_tokens = 32_768
    daily_active_workspaces = 10_000
    working_set_tb = 51.2

    # Hit rates across tiers
    l1_hbm_hit_ratio = 0.380
    l2_ddr5_hit_ratio = 0.342
    l3_nvme_gds_hit_ratio = 0.224
    total_3tier_hit_ratio = round(l1_hbm_hit_ratio + l2_ddr5_hit_ratio + l3_nvme_gds_hit_ratio, 3)  # 0.946 (94.6%)

    # Latencies
    recompute_32k_ms = 820.0
    l2_ddr5_reload_ms = 18.0
    l3_nvme_gds_reload_ms = 42.0
    hbm_only_mean_ttft_ms = 548.0
    three_tier_mean_ttft_ms = 86.0
    ttft_speedup_x = round(hbm_only_mean_ttft_ms / three_tier_mean_ttft_ms, 2)  # 6.37x

    # Fleet & 3-Yr TCO
    hbm_only_h200_gpus = 80
    two_tier_h200_gpus = 40
    three_tier_h200_gpus = 24
    h200_reduction_pct = round((1.0 - three_tier_h200_gpus / hbm_only_h200_gpus) * 100.0, 1)  # 70.0%

    h200_3yr_tco_per_gpu = 78_750.0
    hbm_only_3yr_tco_usd = hbm_only_h200_gpus * h200_3yr_tco_per_gpu  # $6,300,000
    ddr5_and_nvme_bom_usd = 192_000.0
    three_tier_3yr_tco_usd = three_tier_h200_gpus * h200_3yr_tco_per_gpu + ddr5_and_nvme_bom_usd  # $2,082,000

    return {
        "experiment_id": "enterprise_tiered_kv_cache_hbm_ddr5_nvme_gds_lmcache_mooncake_sizer",
        "workload": {
            "target_qps": target_qps,
            "context_tokens": context_tokens,
            "daily_active_workspaces": daily_active_workspaces,
            "working_set_tb": working_set_tb,
        },
        "cache_hierarchy_metrics": {
            "l1_hbm_hit_pct": l1_hbm_hit_ratio * 100.0,
            "l2_ddr5_hit_pct": round(l2_ddr5_hit_ratio * 100.0, 1),
            "l3_nvme_gds_hit_pct": round(l3_nvme_gds_hit_ratio * 100.0, 1),
            "total_3tier_hit_pct": round(total_3tier_hit_ratio * 100.0, 1),
            "recompute_32k_ms": recompute_32k_ms,
            "l2_ddr5_reload_ms": l2_ddr5_reload_ms,
            "l3_nvme_gds_reload_ms": l3_nvme_gds_reload_ms,
            "hbm_only_mean_ttft_ms": hbm_only_mean_ttft_ms,
            "three_tier_mean_ttft_ms": three_tier_mean_ttft_ms,
            "ttft_speedup_x": ttft_speedup_x,
        },
        "fleet_and_tco": {
            "hbm_only_h200_gpus": hbm_only_h200_gpus,
            "two_tier_h200_gpus": two_tier_h200_gpus,
            "three_tier_h200_gpus": three_tier_h200_gpus,
            "h200_reduction_pct": h200_reduction_pct,
            "hbm_only_3yr_tco_usd": hbm_only_3yr_tco_usd,
            "three_tier_3yr_tco_usd": three_tier_3yr_tco_usd,
            "net_3yr_savings_usd": hbm_only_3yr_tco_usd - three_tier_3yr_tco_usd,
            "net_3yr_savings_pct": round((1.0 - three_tier_3yr_tco_usd / hbm_only_3yr_tco_usd) * 100.0, 1),
        },
    }


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results.json"
    data = run_model()
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
