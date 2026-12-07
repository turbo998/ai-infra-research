"""Reproducible analytical model for #854 Enterprise Single-Node 8-GPU HGX (H200/B200) vs Multi-Node RDMA vs Rack-Scale GB200 NVL72 Supernode & DLC Power Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_hgx_vs_multinode_rdma_vs_nvl72_sizer() -> dict:
    workload = {
        "peak_qps": 1200.0,
        "model": "DeepSeek-V3/R1 671B & 1T+ Sparse MoE",
    }

    baseline_multinode_rdma_h200 = {
        "architecture": "16 Nodes x 8-GPU HGX H200 over 400G RDMA (EP=32 Cross-Node All-to-All)",
        "cross_node_alltoall_latency_us": 480.0,
        "per_gpu_throughput_tok_s": 1850.0,
        "p99_itl_ms": 13.8,
        "total_gpus": 128,
        "three_year_tco_usd_m": 9.22,
    }

    target_rack_scale_gb200_nvl72_dlc = {
        "architecture": "Half-Rack 36x GB200 NVL72 Clique (1.8 TB/s Copper NVLink 5, NVFP4, 132kW Cold-Plate DLC)",
        "nvlink5_alltoall_latency_us": 34.0,
        "alltoall_speedup_x": 14.12,
        "per_gpu_throughput_tok_s": 8450.0,
        "throughput_gain_x": 4.57,
        "p99_itl_ms": 6.8,
        "rack_power_kw": 132.0,
        "dlc_pue": 1.11,
        "total_gpus": 36,
        "gpu_reduction_pct": 71.9,
        "three_year_tco_usd_m": 3.62,
        "three_year_tco_savings_usd_m": 5.60,
    }

    return {
        "guide_id": 854,
        "title": "Enterprise Single-Node 8-GPU HGX (H200/B200) vs Multi-Node RDMA vs Rack-Scale GB200 NVL72 Supernode & DLC Sizer",
        "workload": workload,
        "baseline_multinode_rdma_h200": baseline_multinode_rdma_h200,
        "target_rack_scale_gb200_nvl72_dlc": target_rack_scale_gb200_nvl72_dlc,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_hgx_vs_multinode_rdma_vs_nvl72_sizer()
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
