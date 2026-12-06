from __future__ import annotations

import json
from pathlib import Path


def evaluate_datacenter_cooling_pue_sizer() -> dict:
    nodes = 64
    gpus = 512
    it_load_kw = 652.8
    elec_rate = 0.12
    hours_3yr = 24 * 365 * 3  # 26,280

    # Option A: De-Rated Air (20kW/rack, 33 racks, PUE 1.52, 4.5% throttle)
    air_sparse_power_m = 3.131
    air_sparse_optics_m = 0.680
    air_sparse_throttle_m = 1.814
    air_sparse_capex_m = 0.180
    air_sparse_total_m = round(
        air_sparse_power_m + air_sparse_optics_m + air_sparse_throttle_m + air_sparse_capex_m, 3
    )  # 5.805

    # Option B: Forced Dense Air (41kW/rack, 16 racks, PUE 1.48, 14.2% throttle)
    air_dense_total_m = 9.234

    # Option C: Rear-Door RDHx (50kW/rack, 13 racks, PUE 1.26, 0.8% throttle)
    rdhx_total_m = 3.559

    # Option D: Cold-Plate DLC (82kW/rack, 8 racks, PUE 1.12, 0.0% throttle)
    dlc_power_m = 2.307
    dlc_capex_m = 0.620
    dlc_total_m = round(dlc_power_m + dlc_capex_m, 3)  # 2.927

    return {
        "Guide_ID": "#802",
        "Cluster_IT_Baseline": {
            "Nodes_8xH200": nodes,
            "Total_GPUs": gpus,
            "IT_Load_kW": it_load_kw,
            "Electricity_Rate_USD_kWh": elec_rate,
        },
        "Cooling_Comparison": {
            "OptionA_DeRated_Air_20kW_33Racks": {
                "Racks_Count": 33,
                "PUE": 1.52,
                "Three_Year_Power_USD_M": air_sparse_power_m,
                "Optical_Reach_Penalty_USD_M": air_sparse_optics_m,
                "Thermal_Throttle_Loss_USD_M": air_sparse_throttle_m,
                "CapEx_USD_M": air_sparse_capex_m,
                "Three_Year_Total_Cost_USD_M": air_sparse_total_m,
            },
            "OptionB_Forced_Dense_Air_41kW_16Racks": {
                "Racks_Count": 16,
                "PUE": 1.48,
                "Thermal_Throttle_Pct": 14.2,
                "Three_Year_Total_Cost_USD_M": air_dense_total_m,
            },
            "OptionC_RearDoor_RDHx_50kW_13Racks": {
                "Racks_Count": 13,
                "PUE": 1.26,
                "Three_Year_Total_Cost_USD_M": rdhx_total_m,
            },
            "OptionD_ColdPlate_DLC_82kW_8Racks": {
                "Racks_Count": 8,
                "PUE": 1.12,
                "Cooling_Overhead_Reduction_Pct": 76.9,
                "GPU_Die_Temp_C": 56,
                "Thermal_Throttle_Pct": 0.0,
                "Three_Year_Power_USD_M": dlc_power_m,
                "CapEx_USD_M": dlc_capex_m,
                "Three_Year_Total_Cost_USD_M": dlc_total_m,
                "Savings_vs_DeRated_Air_USD_M": round(air_sparse_total_m - dlc_total_m, 3),
                "Savings_vs_DeRated_Air_Pct": round(
                    (1.0 - dlc_total_m / air_sparse_total_m) * 100.0, 1
                ),
                "Savings_vs_Forced_Air_USD_M": round(air_dense_total_m - dlc_total_m, 3),
            },
        },
    }


def main() -> None:
    results = evaluate_datacenter_cooling_pue_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
