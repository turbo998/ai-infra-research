from __future__ import annotations

import json
from pathlib import Path


def evaluate_optical_copper_interconnect_sizer() -> dict:
    gpus = 1024
    endpoints = 3072

    all_dsp_bom_m = 3.379
    all_dsp_power_m = 0.216
    all_dsp_flap_loss_m = 1.184
    all_dsp_total_3yr_m = round(all_dsp_bom_m + all_dsp_power_m + all_dsp_flap_loss_m, 3)  # 4.779

    hybrid_bom_m = 1.044
    hybrid_power_m = 0.068
    hybrid_flap_loss_m = 0.180
    hybrid_total_3yr_m = round(hybrid_bom_m + hybrid_power_m + hybrid_flap_loss_m, 3)  # 1.292

    return {
        "Guide_ID": "#812",
        "Cluster_Fabric": {
            "GPUs": gpus,
            "High_Speed_Endpoints": endpoints,
            "Distance_Tier_Mix_Pct": {
                "Tier1_DAC_Under3m": 45.0,
                "Tier2_AEC_3to7m": 20.0,
                "Tier3_LPO_7to30m": 10.0,
                "Tier4_Spine_DSP_Over30m": 25.0,
            },
        },
        "Interconnect_Comparison": {
            "OptionA_All_Pluggable_DSP_Optics": {
                "Hardware_BOM_USD_M": all_dsp_bom_m,
                "Module_Power_kW": 52.2,
                "Three_Year_Power_USD_M": all_dsp_power_m,
                "Annual_Link_Flaps": 42,
                "Three_Year_Flap_Outage_Loss_USD_M": all_dsp_flap_loss_m,
                "Three_Year_Total_TCO_USD_M": all_dsp_total_3yr_m,
            },
            "OptionB_LPO_Plus_Spine_DSP": {
                "Hardware_BOM_USD_M": 2.488,
                "Module_Power_kW": 31.9,
                "Annual_Link_Flaps": 26,
                "Three_Year_Total_TCO_USD_M": 3.353,
            },
            "OptionC_InRack_DAC_Plus_CrossRack_DSP": {
                "Hardware_BOM_USD_M": 2.058,
                "Module_Power_kW": 33.5,
                "Annual_Link_Flaps": 24,
                "Three_Year_Total_TCO_USD_M": 2.874,
            },
            "OptionD_4Tier_DAC_AEC_LPO_DSP_Hybrid": {
                "Hardware_BOM_USD_M": hybrid_bom_m,
                "BOM_Reduction_Pct": round((1.0 - hybrid_bom_m / all_dsp_bom_m) * 100.0, 1),
                "Module_Power_kW": 16.5,
                "Power_Reduction_Pct": round((1.0 - 16.5 / 52.2) * 100.0, 1),
                "Three_Year_Power_USD_M": hybrid_power_m,
                "Annual_Link_Flaps": 11,
                "Link_Flap_Reduction_Pct": round((1.0 - 11 / 42) * 100.0, 1),
                "Three_Year_Flap_Outage_Loss_USD_M": hybrid_flap_loss_m,
                "Three_Year_Total_TCO_USD_M": hybrid_total_3yr_m,
                "Three_Year_Net_Savings_USD_M": round(
                    all_dsp_total_3yr_m - hybrid_total_3yr_m, 3
                ),
                "TCO_Reduction_Pct": round(
                    (1.0 - hybrid_total_3yr_m / all_dsp_total_3yr_m) * 100.0, 1
                ),
            },
        },
    }


def main() -> None:
    results = evaluate_optical_copper_interconnect_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
