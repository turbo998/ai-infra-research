from __future__ import annotations

import json
from pathlib import Path


def evaluate_multimodal_doc_and_video_rag_sizer() -> dict:
    pdf_pages_per_mo_m = 10.0
    video_hours_per_mo = 50_000
    tco_per_h200_3yr_m = 0.07875

    # Weighted page latency (ms): 72% * 18ms + 20% * 140ms + 8% * 462.5ms = 78.0ms
    weighted_page_ms = round(0.72 * 18.0 + 0.20 * 140.0 + 0.08 * 462.5, 1)  # 78.0

    brute_force_gpus = 156  # 96 doc + 60 video
    routed_phash_gpus = 20  # 14 doc + 6 video

    brute_3yr_tco_m = round(brute_force_gpus * tco_per_h200_3yr_m, 3)  # 12.285
    routed_3yr_tco_m = round(routed_phash_gpus * tco_per_h200_3yr_m, 3)  # 1.575

    return {
        "Guide_ID": "#804",
        "Workload": {
            "Monthly_PDF_Pages_M": pdf_pages_per_mo_m,
            "Monthly_Video_Hours": video_hours_per_mo,
            "Doc_Complexity_Split_Pct": {
                "Tier1_Simple_Digital_Text": 72.0,
                "Tier2_Complex_Tables_Forms": 20.0,
                "Tier3_Dense_Charts_CAD": 8.0,
            },
        },
        "Pipeline_Comparison": {
            "OptionA_Legacy_OCR_Only": {
                "Mean_Page_Latency_ms": 22.0,
                "Answer_F1_Pct": 68.4,
                "Total_H200_GPUs": 8,
                "Three_Year_TCO_USD_M": 0.630,
                "Accuracy_Pass": False,
            },
            "OptionB_BruteForce_72B_VLM_Plus_1FPS_Video": {
                "Mean_Page_Latency_ms": 1850.0,
                "Video_Frames_Per_Hour": 3600,
                "Monthly_Visual_Tokens_B": 304.0,
                "Answer_F1_Pct": 94.6,
                "Doc_H200_GPUs": 96,
                "Video_H200_GPUs": 60,
                "Total_H200_GPUs": brute_force_gpus,
                "Three_Year_TCO_USD_M": brute_3yr_tco_m,
            },
            "OptionC_Uniform_7B_VLM_Plus_02FPS_Video": {
                "Mean_Page_Latency_ms": 210.0,
                "Video_Frames_Per_Hour": 720,
                "Monthly_Visual_Tokens_B": 73.6,
                "Answer_F1_Pct": 85.2,
                "Total_H200_GPUs": 48,
                "Three_Year_TCO_USD_M": 3.780,
            },
            "OptionD_3Tier_Router_ColPali_Plus_pHash_Video": {
                "Weighted_Mean_Page_Latency_ms": weighted_page_ms,
                "Page_Speedup_vs_Brute_x": round(1850.0 / weighted_page_ms, 1),
                "Video_Keyframes_Per_Hour": 260,
                "Video_Frame_Reduction_Pct": round((1.0 - 260.0 / 3600.0) * 100.0, 1),
                "Monthly_Visual_Tokens_B": 23.7,
                "Visual_Token_Reduction_Pct": round((1.0 - 23.7 / 304.0) * 100.0, 1),
                "Answer_F1_Pct": 94.8,
                "Doc_H200_GPUs": 14,
                "Video_H200_GPUs": 6,
                "Total_H200_GPUs": routed_phash_gpus,
                "Three_Year_TCO_USD_M": routed_3yr_tco_m,
                "Three_Year_Savings_USD_M": round(brute_3yr_tco_m - routed_3yr_tco_m, 2),
                "TCO_Reduction_Pct": round(
                    (1.0 - routed_3yr_tco_m / brute_3yr_tco_m) * 100.0, 1
                ),
            },
        },
    }


def main() -> None:
    results = evaluate_multimodal_doc_and_video_rag_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
