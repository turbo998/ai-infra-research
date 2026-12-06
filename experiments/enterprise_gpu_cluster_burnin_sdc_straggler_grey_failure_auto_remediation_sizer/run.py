from __future__ import annotations

import json
from pathlib import Path


def evaluate_cluster_burnin_sdc_straggler_sizer() -> dict:
    fleet_gpus = 512
    hot_spare_gpus = 16
    tco_per_h200_3yr_m = 0.07875
    fleet_base_3yr_tco_m = round(fleet_gpus * tco_per_h200_3yr_m, 2)  # $40.32M
    hot_spare_3yr_cost_m = round(hot_spare_gpus * tco_per_h200_3yr_m, 2)  # $1.26M

    manual_goodput_pct = 58.2
    dcgm_xid_goodput_pct = 71.5
    weekly_diag_goodput_pct = 81.0
    auto_heal_goodput_pct = 96.4

    manual_waste_3yr_m = round(fleet_base_3yr_tco_m * (1.0 - manual_goodput_pct / 100.0), 3)  # 16.854
    auto_residual_waste_m = round(fleet_base_3yr_tco_m * (1.0 - auto_heal_goodput_pct / 100.0), 3)  # 1.452
    auto_total_cost_m = round(auto_residual_waste_m + hot_spare_3yr_cost_m, 3)  # 2.712
    net_reclaimed_3yr_m = round(manual_waste_3yr_m - auto_total_cost_m, 3)  # 14.142

    return {
        "Guide_ID": "#799",
        "Cluster_Baseline": {
            "Production_H200_GPUs": fleet_gpus,
            "Hot_Spare_H200_GPUs": hot_spare_gpus,
            "Base_3Yr_TCO_USD_M": fleet_base_3yr_tco_m,
            "Weekly_Hard_Xid_Faults": 1.8,
            "Weekly_Grey_Straggler_And_SDC_Faults": 4.2,
            "Single_Grey_Straggler_MFU_Drag_Pct": 34.0,
        },
        "Remediation_Comparison": {
            "OptionA_Reactive_Manual_Ops": {
                "MTTR_Seconds": 23040.0,
                "Goodput_Pct": manual_goodput_pct,
                "Effective_Usable_GPUs": round(fleet_gpus * manual_goodput_pct / 100.0, 1),
                "Three_Year_Waste_USD_M": manual_waste_3yr_m,
            },
            "OptionB_Basic_DCGM_Xid_Only": {
                "Goodput_Pct": dcgm_xid_goodput_pct,
                "Effective_Usable_GPUs": round(fleet_gpus * dcgm_xid_goodput_pct / 100.0, 1),
                "Three_Year_Waste_USD_M": round(
                    fleet_base_3yr_tco_m * (1.0 - dcgm_xid_goodput_pct / 100.0), 3
                ),
            },
            "OptionC_Weekly_Offline_Diag": {
                "MTTR_Seconds": 7560.0,
                "Goodput_Pct": weekly_diag_goodput_pct,
                "Effective_Usable_GPUs": round(fleet_gpus * weekly_diag_goodput_pct / 100.0, 1),
                "Three_Year_Waste_USD_M": round(
                    fleet_base_3yr_tco_m * (1.0 - weekly_diag_goodput_pct / 100.0), 3
                ),
            },
            "OptionD_3Gate_BurnIn_eBPF_Skew_CanarySDC_28s_AutoHeal": {
                "eBPF_Arrival_Skew_Detect_s": 18.0,
                "Pairwise_Probe_Confirm_s": 4.2,
                "K8s_Cordon_HotSpare_Swap_s": 2.7,
                "DRAM_Checkpoint_Resume_s": 3.1,
                "Total_MTTR_Seconds": 28.0,
                "MTTR_Speedup_vs_Manual_x": round(23040.0 / 28.0, 1),
                "Canary_GEMM_SDC_Check_ms": 1.5,
                "Goodput_Pct": auto_heal_goodput_pct,
                "Effective_Usable_GPUs": round(fleet_gpus * auto_heal_goodput_pct / 100.0, 1),
                "Recovered_GPUs_vs_Manual": round(
                    fleet_gpus * (auto_heal_goodput_pct - manual_goodput_pct) / 100.0, 1
                ),
                "Three_Year_Residual_Waste_Plus_Spares_USD_M": auto_total_cost_m,
                "Three_Year_Net_Reclaimed_Value_USD_M": net_reclaimed_3yr_m,
            },
        },
    }


def main() -> None:
    results = evaluate_cluster_burnin_sdc_straggler_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
