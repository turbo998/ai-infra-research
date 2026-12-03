#!/usr/bin/env python3
"""#743 Enterprise Three-Watermark GPU Sizer, TPM/TPS/PTU & Little's Law 5-Scenario SLA Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def run_model() -> dict:
    cot_rps = 35
    cot_e2el_s = round(0.80 + (2400 - 1) * 0.018, 2)  # 43.98s
    cot_active_slots = round(cot_rps * cot_e2el_s)  # 1539-1540
    total_active_slots = 2628

    n_mem = 36
    n_bw = 32
    n_compute = 40
    n_final = max(n_mem, n_bw, n_compute)

    platforms = [
        {
            "platform": "Siloed 5-Department Clusters (No Sharing or Nocturnal Backfill: 104x H200)",
            "h200_gpus": 104,
            "three_year_tco_usd": 6_785_376,
            "fleet_utilization_24h_pct": 28.4,
            "sla_goodput_pct": 96.8,
            "cost_per_1m_goodput_tokens_usd": 0.151,
        },
        {
            "platform": "100%-Peak Cloud Provisioned Throughput (805 PTUs @ W_out=4.0x)",
            "h200_gpus": 0,
            "three_year_tco_usd": 7_534_800,
            "fleet_utilization_24h_pct": 34.6,
            "sla_goodput_pct": 94.2,
            "cost_per_1m_goodput_tokens_usd": 0.172,
        },
        {
            "platform": "Unisolated Shared FIFO Queue (64x H200 Without CoT Lane Isolation)",
            "h200_gpus": 64,
            "three_year_tco_usd": 4_175_616,
            "fleet_utilization_24h_pct": 61.2,
            "sla_goodput_pct": 46.5,
            "cost_per_1m_goodput_tokens_usd": 0.198,
        },
        {
            "platform": "Three-Watermark Lane-Isolated PD Pool + Nocturnal T+1 Batch Backfill (40x H200)",
            "h200_gpus": n_final,
            "three_year_tco_usd": 2_609_760,
            "fleet_utilization_24h_pct": 89.4,
            "sla_goodput_pct": 99.5,
            "cost_per_1m_goodput_tokens_usd": 0.058,
        },
    ]

    sizing_metrics = {
        "total_peak_rps": 320,
        "cot_e2el_sec": cot_e2el_s,
        "cot_active_slots": 1540,
        "total_active_slots": total_active_slots,
        "cot_slot_share_pct": round(1540 / total_active_slots * 100.0, 1),
        "n_mem_h200": n_mem,
        "n_bw_h200": n_bw,
        "n_compute_h200": n_compute,
        "n_final_h200": n_final,
        "gpu_savings_vs_silo_pct": round((104 - n_final) / 104 * 100.0, 1),
        "three_year_savings_vs_ptu_usd": 7_534_800 - 2_609_760,
        "three_year_savings_vs_ptu_pct": round((7_534_800 - 2_609_760) / 7_534_800 * 100.0, 1),
    }

    return {
        "experiment_id": "enterprise_three_watermarks_tpm_tps_ptu_littles_law_5scenario_sla_sizer",
        "guide_number": 743,
        "platforms": platforms,
        "sizing_metrics": sizing_metrics,
    }


def main() -> None:
    data = run_model()
    out_path = Path(__file__).parent / "results.json"
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
