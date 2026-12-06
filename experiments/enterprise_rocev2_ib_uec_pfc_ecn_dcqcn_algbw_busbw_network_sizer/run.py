from __future__ import annotations

import json
from pathlib import Path


def run_model() -> dict:
    total_gpus = 512  # 64 x 8-GPU nodes
    line_rate_gbps = 50.0  # 400 Gbps = 50.0 GB/s unidirectional

    # Option A: Untuned Static-ECMP RoCEv2
    untuned_alltoall_busbw_gbps = 27.0
    untuned_efficiency_pct = round((untuned_alltoall_busbw_gbps / line_rate_gbps) * 100.0, 1)  # 54.0%
    untuned_pfc_storm_rate_pct = 34.2
    stranded_gpu_ratio = 0.21875  # 112 / 512 GPUs wasted waiting on network
    stranded_h200_gpus = int(total_gpus * stranded_gpu_ratio)  # 112x H200
    stranded_gpu_value_usd = stranded_h200_gpus * 78_750.0  # $8,820,000

    # Option B: Proprietary 400G InfiniBand NDR
    ib_ndr_alltoall_busbw_gbps = 47.1
    ib_ndr_efficiency_pct = round((ib_ndr_alltoall_busbw_gbps / line_rate_gbps) * 100.0, 1)  # 94.2%
    ib_ndr_bom_usd = 6_460_000.0

    # Option C: Tuned 8-Rail 400G RoCEv2 (Adaptive Packet Spraying + ECN-First K_min=150KB + OOO Placement)
    tuned_roce_algbw_gbps = 46.5
    tuned_roce_alltoall_busbw_gbps = round(tuned_roce_algbw_gbps * ((total_gpus - 1) / total_gpus), 1)  # 46.4 GB/s
    tuned_roce_efficiency_pct = round((tuned_roce_alltoall_busbw_gbps / line_rate_gbps) * 100.0, 1)  # 92.8%
    tuned_roce_bom_usd = 3_780_000.0

    return {
        "experiment_id": "enterprise_rocev2_ib_uec_pfc_ecn_dcqcn_algbw_busbw_network_sizer",
        "cluster": {
            "total_gpus": total_gpus,
            "nodes": total_gpus // 8,
            "nic_line_rate_gbps": line_rate_gbps,
        },
        "lossless_watermarks_400g": {
            "rtt_us": 12.0,
            "bdp_kb": 75,
            "ecn_k_min_kb": 150,
            "ecn_k_max_kb": 1200,
            "ecn_p_max_pct": 10.0,
            "pfc_x_off_kb": 480,
            "pfc_headroom_kb": 256,
            "pfc_watchdog_ms": 200,
        },
        "bandwidth_and_bom": {
            "untuned_alltoall_busbw_gbps": untuned_alltoall_busbw_gbps,
            "untuned_efficiency_pct": untuned_efficiency_pct,
            "ib_ndr_alltoall_busbw_gbps": ib_ndr_alltoall_busbw_gbps,
            "ib_ndr_efficiency_pct": ib_ndr_efficiency_pct,
            "tuned_roce_alltoall_busbw_gbps": tuned_roce_alltoall_busbw_gbps,
            "tuned_roce_efficiency_pct": tuned_roce_efficiency_pct,
            "ib_ndr_bom_usd": ib_ndr_bom_usd,
            "tuned_roce_bom_usd": tuned_roce_bom_usd,
            "bom_savings_vs_ib_usd": ib_ndr_bom_usd - tuned_roce_bom_usd,
            "bom_savings_vs_ib_pct": round((1.0 - tuned_roce_bom_usd / ib_ndr_bom_usd) * 100.0, 1),
            "recovered_stranded_h200_gpus": stranded_h200_gpus,
            "recovered_stranded_gpu_value_usd": stranded_gpu_value_usd,
        },
    }


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results.json"
    data = run_model()
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
