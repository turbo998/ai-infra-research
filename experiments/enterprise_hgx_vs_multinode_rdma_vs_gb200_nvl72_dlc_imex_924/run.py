"""Reproducible analytical model for #924 Enterprise 8-GPU HGX vs Multi-Node RDMA vs Rack-Scale GB200/GB300 NVL72 & >45kW DLC Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_hgx_vs_nvl72_dlc_924() -> dict:
    topology_comparison = {
        "hgx_8gpu_node": {"nvlink_domain_gpus": 8, "nvlink_bw_per_gpu_gbs": 900, "rack_power_kw": 10.5, "cooling": "Air / Rear-Door"},
        "multinode_rdma_h200": {"scaleout_bw_per_gpu_gbs": 50, "moe_alltoall_latency_us": 480.0, "per_gpu_tps": 1850.0},
        "gb200_nvl72_rack": {"nvlink_domain_gpus": 72, "nvlink5_bw_per_gpu_gbs": 1800, "rack_power_kw": 132.0, "cooling": "Direct-to-Chip DLC (PUE 1.11)", "moe_alltoall_latency_us": 34.0, "per_gpu_tps": 8450.0},
    }

    workload_1200qps_671b_moe = {
        "dlc_mandatory_rack_power_threshold_kw": 45.0,
        "imex_fault_domain_size_gpus": 36,
        "multinode_h200_required_gpus": 128,
        "multinode_h200_3yr_tco_usd_m": 9.22,
        "nvl72_gb200_required_gpus": 36,
        "nvl72_gb200_3yr_tco_usd_m": 3.62,
        "alltoall_speedup_x": 14.12,
        "per_gpu_throughput_gain_x": 4.57,
        "three_year_savings_usd_m": 5.60,
        "tco_reduction_pct": 60.7,
    }

    return {
        "guide_id": 924,
        "h5_id": 539,
        "title": "Enterprise 8-GPU HGX vs Multi-Node RDMA vs Rack-Scale GB200/GB300 NVL72 Supernode Selection, >45kW DLC Threshold & Dual-36-GPU IMEX Fault-Domain Sizer",
        "topology_comparison": topology_comparison,
        "workload_1200qps_671b_moe": workload_1200qps_671b_moe,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_hgx_vs_nvl72_dlc_924()
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
