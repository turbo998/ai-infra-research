from __future__ import annotations

import json
from pathlib import Path


def run_model() -> dict:
    target_qps = 1200.0
    model_params_b = 671.0
    fp8_weights_gb = 671.0
    nvfp4_weights_gb = 336.0

    # Option A: 16x 8-GPU H200 SXM Nodes (128x H200, cross-node 400G RDMA EP=32)
    h200_tok_per_sec_gpu = 1850.0
    h200_p99_itl_ms = 16.8
    h200_ep_alltoall_us = 480.0
    h200_gpus = 128
    h200_3yr_tco_per_gpu = 78_750.0
    h200_3yr_tco_usd = h200_gpus * h200_3yr_tco_per_gpu  # $10,080,000

    # Option B: 8x 8-GPU HGX B200 Nodes (64x B200)
    b200_hgx_tok_per_sec_gpu = 3950.0
    b200_hgx_p99_itl_ms = 11.2
    b200_hgx_gpus = 64
    b200_hgx_3yr_tco_usd = b200_hgx_gpus * 105_000.0  # $6,720,000

    # Option C: GB200/GB300 NVL72 Rack-Scale SuperPod (36x B200 slice active, 1.8 TB/s NVLink5 + NVFP4)
    gb200_nvl72_tok_per_sec_gpu = 8450.0
    throughput_multiplier_vs_h200 = round(gb200_nvl72_tok_per_sec_gpu / h200_tok_per_sec_gpu, 2)  # 4.57x
    gb200_nvl72_p99_itl_ms = 6.8
    gb200_ep_alltoall_us = 34.0
    alltoall_speedup_x = round(h200_ep_alltoall_us / gb200_ep_alltoall_us, 1)  # 14.1x
    gb200_active_gpus = 36
    gb200_3yr_tco_per_gpu = 110_000.0
    gb200_3yr_tco_usd = gb200_active_gpus * gb200_3yr_tco_per_gpu  # $3,960,000

    return {
        "experiment_id": "enterprise_gb200_gb300_nvl72_vs_h200_b200_rack_scale_moe_sizer",
        "workload": {
            "target_qps": target_qps,
            "model": "DeepSeek-R1-671B-MoE",
            "fp8_weights_gb": fp8_weights_gb,
            "nvfp4_weights_gb": nvfp4_weights_gb,
        },
        "performance_comparison": {
            "h200_tok_per_sec_gpu": h200_tok_per_sec_gpu,
            "b200_hgx_tok_per_sec_gpu": b200_hgx_tok_per_sec_gpu,
            "gb200_nvl72_tok_per_sec_gpu": gb200_nvl72_tok_per_sec_gpu,
            "throughput_multiplier_vs_h200": throughput_multiplier_vs_h200,
            "h200_p99_itl_ms": h200_p99_itl_ms,
            "gb200_nvl72_p99_itl_ms": gb200_nvl72_p99_itl_ms,
            "alltoall_speedup_x": alltoall_speedup_x,
        },
        "fleet_and_tco": {
            "h200_gpus": h200_gpus,
            "b200_hgx_gpus": b200_hgx_gpus,
            "gb200_active_gpus": gb200_active_gpus,
            "gpu_count_reduction_pct": round((1.0 - gb200_active_gpus / h200_gpus) * 100.0, 1),
            "h200_3yr_tco_usd": h200_3yr_tco_usd,
            "b200_hgx_3yr_tco_usd": b200_hgx_3yr_tco_usd,
            "gb200_nvl72_3yr_tco_usd": gb200_3yr_tco_usd,
            "savings_vs_h200_usd": h200_3yr_tco_usd - gb200_3yr_tco_usd,
            "savings_vs_h200_pct": round((1.0 - gb200_3yr_tco_usd / h200_3yr_tco_usd) * 100.0, 1),
        },
    }


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results.json"
    data = run_model()
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
