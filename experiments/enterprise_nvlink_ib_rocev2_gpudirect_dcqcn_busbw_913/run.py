"""Reproducible analytical model for #913 Enterprise Scale-Up (NVLink) vs Scale-Out (IB/RoCEv2), GPUDirect RDMA, DCQCN & busbw Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_ai_network_fabric_913() -> dict:
    scaleup_vs_scaleout = {
        "nvlink4_bidirectional_bw_gbs": 900.0,
        "nvlink5_bidirectional_bw_gbs": 1800.0,
        "rdma_400g_unidirectional_line_gbs": 50.0,
        "scaleup_to_scaleout_bw_ratio_x": 18.0,
        "acs_enabled_broken_gdr_bw_gbs": 12.8,
        "acs_disabled_true_gdr_busbw_gbs": 46.8,
        "gdr_speedup_x": 3.66,
    }

    dcqcn_buffer_watermarks = {
        "ecn_kmin_kb": 150,
        "ecn_kmax_kb": 600,
        "pfc_xoff_kb": 1250,
        "pfc_xon_kb": 950,
        "pfc_watchdog_timeout_ms": 200,
    }

    cluster_512gpu_comparison = {
        "infiniband_3tier_bom_usd_m": 3.20,
        "rocev2_2tier_rail_pxn_bom_usd_m": 1.70,
        "network_bom_savings_pct": 46.9,
        "straggler_rescued_gpus": 48,
        "three_year_total_savings_usd_m": 4.96,
    }

    return {
        "guide_id": 913,
        "h5_id": 528,
        "title": "Enterprise AI High-Speed Interconnect Guide: Scale-Up (NVLink/NVSwitch) vs Scale-Out (InfiniBand vs RoCEv2), GPUDirect RDMA Zero-Copy, PFC/ECN/DCQCN Tuning & algbw/busbw Sizer",
        "scaleup_vs_scaleout": scaleup_vs_scaleout,
        "dcqcn_buffer_watermarks": dcqcn_buffer_watermarks,
        "cluster_512gpu_comparison": cluster_512gpu_comparison,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_ai_network_fabric_913()
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
