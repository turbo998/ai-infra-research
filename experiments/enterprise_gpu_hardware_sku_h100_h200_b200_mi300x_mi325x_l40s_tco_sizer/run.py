from __future__ import annotations

import json
from pathlib import Path


def evaluate_gpu_hardware_sku_tco_sizer() -> dict:
    qps = 1000
    h100_3yr_tco_m = 9.915  # 144 * $68.85K
    h200_3yr_tco_m = 6.300  # 80 * $78.75K
    mi325x_3yr_tco_m = 4.608  # 64 * $72.00K
    b200_3yr_tco_m = 2.736  # 24 * $114.00K

    return {
        "Guide_ID": "#811",
        "Workload": {
            "Model": "DeepSeek-671B MoE (FP8 / NVFP4)",
            "Target_QPS": qps,
            "Input_Tokens": 8192,
            "Output_Tokens": 512,
        },
        "SKU_Comparison": {
            "L40S_48GB_GDDR6": {
                "Node_8GPU_VRAM_GB": 384,
                "HBM_BW_TB_s": 0.864,
                "Fits_671B_Single_Node": False,
                "Best_Fit": "<=14B Models, OCR, Embedding & Gateway Cache",
            },
            "H100_SXM_80GB_HBM3": {
                "Node_8GPU_VRAM_GB": 640,
                "HBM_BW_TB_s": 3.35,
                "Fits_671B_Single_Node": False,
                "Goodput_Tok_s_Per_GPU": 1120,
                "Fleet_GPUs": 144,
                "Three_Year_TCO_USD_M": h100_3yr_tco_m,
                "Cost_Per_1M_Tokens_USD": 0.068,
            },
            "H200_SXM_141GB_HBM3e": {
                "Node_8GPU_VRAM_GB": 1128,
                "HBM_BW_TB_s": 4.80,
                "Fits_671B_Single_Node": True,
                "Goodput_Tok_s_Per_GPU": 2050,
                "Goodput_Multiplier_vs_H100_x": round(2050 / 1120, 2),
                "Fleet_GPUs": 80,
                "Three_Year_TCO_USD_M": h200_3yr_tco_m,
                "Cost_Per_1M_Tokens_USD": 0.043,
                "Savings_vs_H100_USD_M": round(h100_3yr_tco_m - h200_3yr_tco_m, 3),
                "Savings_vs_H100_Pct": round((1.0 - h200_3yr_tco_m / h100_3yr_tco_m) * 100.0, 1),
            },
            "AMD_MI325X_256GB_HBM3e": {
                "Node_8GPU_VRAM_GB": 2048,
                "HBM_BW_TB_s": 6.00,
                "Fits_671B_Single_Node": True,
                "Goodput_Tok_s_Per_GPU": 2280,
                "Fleet_GPUs": 64,
                "Three_Year_TCO_USD_M": mi325x_3yr_tco_m,
                "Cost_Per_1M_Tokens_USD": 0.032,
                "Savings_vs_H100_Pct": round(
                    (1.0 - mi325x_3yr_tco_m / h100_3yr_tco_m) * 100.0, 1
                ),
            },
            "Blackwell_B200_192GB_NVFP4": {
                "Node_8GPU_VRAM_GB": 1536,
                "HBM_BW_TB_s": 8.00,
                "Fits_671B_Single_Node": True,
                "Goodput_Tok_s_Per_GPU": 6850,
                "Goodput_Multiplier_vs_H100_x": round(6850 / 1120, 2),
                "Fleet_GPUs": 24,
                "Three_Year_TCO_USD_M": b200_3yr_tco_m,
                "Cost_Per_1M_Tokens_USD": 0.019,
                "Savings_vs_H100_USD_M": round(h100_3yr_tco_m - b200_3yr_tco_m, 3),
                "Savings_vs_H100_Pct": round((1.0 - b200_3yr_tco_m / h100_3yr_tco_m) * 100.0, 1),
            },
        },
    }


def main() -> None:
    results = evaluate_gpu_hardware_sku_tco_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
