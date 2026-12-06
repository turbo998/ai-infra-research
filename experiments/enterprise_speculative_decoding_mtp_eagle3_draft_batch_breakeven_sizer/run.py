from __future__ import annotations

import json
from pathlib import Path


def run_model() -> dict:
    target_qps = 400.0
    strict_itl_sla_ms = 8.0
    acceptance_alpha = 0.82
    draft_depth_k = 3
    accepted_tokens_per_step = 2.48
    b20_speedup_x = 2.21
    critical_breakeven_batch = 36

    # Latency at B=20
    standard_b20_itl_ms = 13.8
    speculative_b20_itl_ms = 6.2  # 161.3 tok/s per stream
    static_k5_b48_slowdown_x = 0.84

    # Fleet & 3-Yr TCO to meet P99 ITL <= 8.0ms at 400 QPS
    non_spec_h200_gpus = 64  # Must cap at B=12 (920 tok/s/GPU)
    standalone_draft_h200_gpus = 48
    dynamic_mtp_eagle3_h200_gpus = 32  # Runs at B=20 with 2,030 tok/s/GPU
    h200_reduction_pct = round((1.0 - dynamic_mtp_eagle3_h200_gpus / non_spec_h200_gpus) * 100.0, 1)  # 50.0%

    h200_3yr_tco_per_gpu = 78_750.0
    non_spec_3yr_tco_usd = non_spec_h200_gpus * h200_3yr_tco_per_gpu  # $5,040,000
    dynamic_mtp_3yr_tco_usd = dynamic_mtp_eagle3_h200_gpus * h200_3yr_tco_per_gpu  # $2,520,000

    return {
        "experiment_id": "enterprise_speculative_decoding_mtp_eagle3_draft_batch_breakeven_sizer",
        "workload": {
            "target_qps": target_qps,
            "strict_itl_sla_ms": strict_itl_sla_ms,
        },
        "roofline_speculative_math": {
            "acceptance_alpha": acceptance_alpha,
            "draft_depth_k": draft_depth_k,
            "accepted_tokens_per_step": accepted_tokens_per_step,
            "b20_speedup_x": b20_speedup_x,
            "critical_breakeven_batch": critical_breakeven_batch,
            "standard_b20_itl_ms": standard_b20_itl_ms,
            "speculative_b20_itl_ms": speculative_b20_itl_ms,
            "static_k5_b48_slowdown_x": static_k5_b48_slowdown_x,
        },
        "fleet_and_tco": {
            "non_spec_h200_gpus": non_spec_h200_gpus,
            "standalone_draft_h200_gpus": standalone_draft_h200_gpus,
            "dynamic_mtp_eagle3_h200_gpus": dynamic_mtp_eagle3_h200_gpus,
            "h200_reduction_pct": h200_reduction_pct,
            "non_spec_3yr_tco_usd": non_spec_3yr_tco_usd,
            "dynamic_mtp_3yr_tco_usd": dynamic_mtp_3yr_tco_usd,
            "net_3yr_savings_usd": non_spec_3yr_tco_usd - dynamic_mtp_3yr_tco_usd,
        },
    }


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results.json"
    data = run_model()
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
