from __future__ import annotations

import json
from pathlib import Path


def evaluate_structured_output_and_guardrails_sizer() -> dict:
    qps = 1000
    vocab_size = 128256
    tco_per_h200_3yr_m = 0.07875

    baseline_gpus = 80  # 56 main (with 18.5% retry waste) + 24 serial 8B guardrail GPUs
    optimized_gpus = 46  # 44 main (zero retry) + 2x H200 MIG guardrail GPUs

    baseline_3yr_tco_m = round(baseline_gpus * tco_per_h200_3yr_m, 3)  # 6.300
    optimized_3yr_tco_m = round(optimized_gpus * tco_per_h200_3yr_m, 3)  # 3.6225 -> 3.623

    return {
        "Guide_ID": "#803",
        "Workload": {
            "Agentic_QPS": qps,
            "Vocabulary_Size": vocab_size,
            "Context_Independent_Vocab_Share_Pct": 99.1,
        },
        "Architecture_Comparison": {
            "OptionA_PostParse_Retry_Plus_Serial_8B_Guardrail": {
                "First_Pass_Valid_JSON_Pct": 88.2,
                "Retry_Compute_Waste_Pct": 18.5,
                "Added_Guardrail_TTFT_ms": 380.0,
                "P99_TTFT_ms": 640,
                "P99_ITL_ms": 18.2,
                "Total_H200_GPUs": baseline_gpus,
                "Three_Year_TCO_USD_M": baseline_3yr_tco_m,
            },
            "OptionB_Naive_Dynamic_FSM_Plus_Serial_Guardrail": {
                "First_Pass_Valid_JSON_Pct": 100.0,
                "Mask_Overhead_ms_per_tok": 14.50,
                "P99_TTFT_ms": 350,
                "P99_ITL_ms": 24.8,
                "Total_H200_GPUs": 88,
                "Three_Year_TCO_USD_M": 6.930,
            },
            "OptionC_XGrammar_Plus_Serial_Blocking_Guardrail": {
                "First_Pass_Valid_JSON_Pct": 100.0,
                "Mask_Overhead_ms_per_tok": 0.04,
                "Added_Guardrail_TTFT_ms": 190.0,
                "P99_TTFT_ms": 350,
                "P99_ITL_ms": 10.4,
                "Total_H200_GPUs": 56,
                "Three_Year_TCO_USD_M": 4.410,
            },
            "OptionD_XGrammar_38us_Plus_Parallel_Speculative_MIG_Guardrail": {
                "First_Pass_Valid_JSON_Pct": 100.0,
                "CPU_Mask_Compute_us": 38.0,
                "Mask_Speedup_vs_Naive_FSM_x": round(14500.0 / 38.0, 1),
                "Input_Shield_Latency_ms": 14.0,
                "Added_Guardrail_TTFT_ms": 0.0,
                "P99_TTFT_ms": 160,
                "P99_ITL_ms": 10.4,
                "Main_LLM_H200_GPUs": 44,
                "Guardrail_MIG_H200_GPUs": 2,
                "Total_H200_GPUs": optimized_gpus,
                "Three_Year_TCO_USD_M": optimized_3yr_tco_m,
                "Three_Year_Savings_USD_M": round(baseline_3yr_tco_m - optimized_3yr_tco_m, 3),
                "TCO_Reduction_Pct": round(
                    (1.0 - optimized_3yr_tco_m / baseline_3yr_tco_m) * 100.0, 1
                ),
            },
        },
    }


def main() -> None:
    results = evaluate_structured_output_and_guardrails_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
