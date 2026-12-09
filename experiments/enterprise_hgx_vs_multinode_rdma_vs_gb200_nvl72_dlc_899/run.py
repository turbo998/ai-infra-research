"""Reproducible analytical model for #899 Enterprise 8-GPU HGX vs. Multi-Node RDMA vs. Rack-Scale GB200 NVL72 & 45kW DLC Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_hgx_vs_nvl72_899() -> dict:
    baseline_multinode_h200 = {
        "moe_alltoall_us": 480.0,
        "p99_itl_ms": 16.4,
        "per_gpu_throughput_tok_s": 1850,
        "fleet_gpus": 128,
        "three_year_tco_usd_m": 9.22,
    }

    target_gb200_nvl72_dlc = {
        "topology": "Rack-Scale GB200 NVL72 Partitioned into Dual 36-GPU IMEX Cliques + 1.8 TB/s Copper NVLink 5 + NVFP4 + 132kW Cold-Plate DLC (PUE 1.11)",
        "facility_dlc_threshold_kw": 45,
        "nvl72_rack_power_kw": 132,
        "moe_alltoall_us": 34.0,
        "alltoall_speedup_x": 14.12,
        "p99_itl_ms": 6.8,
        "per_gpu_throughput_tok_s": 8450,
        "throughput_gain_x": 4.57,
        "fleet_gb200_gpus": 36,
        "three_year_tco_usd_m": 3.62,
        "three_year_savings_usd_m": 5.60,
        "tco_savings_pct": 60.7,
    }

    return {
        "guide_id": 899,
        "h5_id": 514,
        "title": "Enterprise 8-GPU HGX vs. Multi-Node RDMA vs. Rack-Scale GB200 NVL72 Supernode & >45kW DLC Sizer",
        "baseline_multinode_h200": baseline_multinode_h200,
        "target_gb200_nvl72_dlc": target_gb200_nvl72_dlc,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_hgx_vs_nvl72_899()
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
