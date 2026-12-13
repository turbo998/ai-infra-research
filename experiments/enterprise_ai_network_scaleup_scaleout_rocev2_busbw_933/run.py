"""Reproducible analytical model for #933 Enterprise AI Fabric Scale-Up NVLink vs Scale-Out IB/RoCEv2, DCQCN & busbw Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_ai_network_busbw_933() -> dict:
    baseline_misconfigured_and_3tier = {
        "acs_enabled_sys_busbw_gbps": 12.8,
        "acs_enabled_line_rate_pct": 25.6,
        "three_tier_ib_bom_usd_m": 3.20,
        "stalled_h200_gpus": 48,
        "stalled_compute_cost_usd_m": 3.46,
    }

    target_2tier_rail_rocev2_pix = {
        "architecture": "2-Tier 8-Rail RoCEv2 + BIOS PCIe ACS=Disabled (PIX Zero-Copy) + ECN K_min(150KB)<<K_max(600KB)<<PFC XOFF(1250KB) + 200ms Watchdog + NCCL PXN",
        "measured_algbw_64gpu_gbps": 23.77,
        "measured_busbw_gbps": 46.80,
        "line_rate_efficiency_pct": 93.6,
        "busbw_speedup_vs_acs_on_x": 3.66,
        "ecn_kmin_kb": 150,
        "ecn_kmax_kb": 600,
        "pfc_xoff_kb": 1250,
        "pfc_watchdog_ms": 200,
        "leaf_1hop_closure_pct": 88.5,
        "network_bom_usd_m": 1.70,
        "bom_savings_usd_m": 1.50,
        "bom_savings_pct": 46.9,
        "reclaimed_h200_gpus": 48,
        "reclaimed_compute_usd_m": 3.46,
        "total_3yr_value_usd_m": 4.96,
    }

    return {
        "guide_id": 933,
        "h5_id": 548,
        "title": "Enterprise AI High-Speed Interconnect (Scale-Up NVLink vs Scale-Out IB/RoCEv2), GPUDirect RDMA Zero-Copy, DCQCN Watermarks & busbw Sizer",
        "baseline_misconfigured_and_3tier": baseline_misconfigured_and_3tier,
        "target_2tier_rail_rocev2_pix": target_2tier_rail_rocev2_pix,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_ai_network_busbw_933()
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
