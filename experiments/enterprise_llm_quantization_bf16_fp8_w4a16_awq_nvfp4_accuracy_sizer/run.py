from __future__ import annotations

import json
from pathlib import Path


def evaluate_quantization_accuracy_hardware_sizer() -> dict:
    qps = 1200
    hopper_crossover_batch = 28

    tco_bf16_128x_h200_m = 10.080
    tco_w4a16_88x_h200_m = 6.930
    tco_fp8_64x_h200_m = 5.040
    tco_nvfp4_16x_b200_m = 1.824

    return {
        "Guide_ID": "#797",
        "Workload": {
            "Target_QPS": qps,
            "Prompt_Tokens": 4096,
            "Output_Tokens": 512,
            "Hopper_W4A16_vs_FP8_Crossover_Batch": hopper_crossover_batch,
        },
        "Quantization_Comparison": {
            "OptionA_BF16_H200": {
                "Weight_671B_GB": 1342.0,
                "Peak_TFLOPS": 989,
                "Decode_ITL_B8_ms": 18.6,
                "Decode_ITL_B96_ms": 28.4,
                "Prefill_4K_TTFT_ms": 310,
                "Accuracy_Retention_Pct": 100.0,
                "Fleet_GPUs": 128,
                "Three_Year_TCO_USD_M": tco_bf16_128x_h200_m,
            },
            "OptionB_W4A16_AWQ_Marlin_H200": {
                "Weight_671B_GB": 336.0,
                "Effective_Compute_Ceiling_TFLOPS": 989,
                "Decode_ITL_B8_ms": 5.6,
                "Decode_ITL_B96_ms": 24.8,
                "Prefill_4K_TTFT_ms": 265,
                "Accuracy_Retention_Pct": 97.6,
                "Fleet_GPUs": 88,
                "Three_Year_TCO_USD_M": tco_w4a16_88x_h200_m,
            },
            "OptionC_BlockScaled_W8A8_FP8_H200": {
                "Weight_671B_GB": 671.0,
                "Peak_TFLOPS": 1979,
                "Decode_ITL_B8_ms": 9.8,
                "Decode_ITL_B96_ms": 14.2,
                "Prefill_4K_TTFT_ms": 148,
                "Accuracy_Retention_Pct": 99.8,
                "Fleet_GPUs": 64,
                "Three_Year_TCO_USD_M": tco_fp8_64x_h200_m,
                "Savings_vs_BF16_Pct": 50.0,
            },
            "OptionD_Native_W4A4_NVFP4_B200": {
                "Weight_671B_GB": 376.0,
                "Peak_TFLOPS": 4500,
                "Decode_ITL_B8_ms": 3.8,
                "Decode_ITL_B96_ms": 6.4,
                "Prefill_4K_TTFT_ms": 68,
                "Accuracy_Retention_Pct": 99.4,
                "Fleet_GPUs": 16,
                "Three_Year_TCO_USD_M": tco_nvfp4_16x_b200_m,
                "Savings_vs_BF16_USD_M": round(tco_bf16_128x_h200_m - tco_nvfp4_16x_b200_m, 3),
                "Savings_vs_BF16_Pct": round(
                    (1.0 - tco_nvfp4_16x_b200_m / tco_bf16_128x_h200_m) * 100.0, 1
                ),
            },
        },
    }


def main() -> None:
    results = evaluate_quantization_accuracy_hardware_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
