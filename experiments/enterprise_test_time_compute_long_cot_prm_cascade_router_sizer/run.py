from __future__ import annotations

import json
from pathlib import Path


def evaluate_ttc_prm_cascade_router_sizer() -> dict:
    qps = 500
    tco_per_h200_3yr_m = 0.07875

    unconstrained_out_tok = 5400  # 4800 CoT + 600 answer
    routed_prm_cot_tok = int(0.55 * 0 + 0.30 * 760 + 0.15 * 1680)  # 480
    routed_prm_out_tok = routed_prm_cot_tok + 600  # 1080

    unconstrained_gpus = 192
    routed_prm_gpus = 40

    unconstrained_3yr_tco_m = round(unconstrained_gpus * tco_per_h200_3yr_m, 2)  # 15.12
    routed_prm_3yr_tco_m = round(routed_prm_gpus * tco_per_h200_3yr_m, 2)  # 3.15

    return {
        "Guide_ID": "#806",
        "Workload": {
            "Total_QPS": qps,
            "Tier1_Factual_Share_Pct": 55.0,
            "Tier2_Moderate_SQL_Code_Share_Pct": 30.0,
            "Tier3_Hard_Reasoning_Share_Pct": 15.0,
        },
        "Policy_Comparison": {
            "OptionA_Unconstrained_671B_Reasoning": {
                "Mean_CoT_Tokens": 4800,
                "Mean_Total_Output_Tokens": unconstrained_out_tok,
                "Cluster_Decode_Tok_s": qps * unconstrained_out_tok,
                "Mean_E2EL_s": 34.2,
                "Hard_Benchmark_Accuracy_Pct": 92.4,
                "Fleet_H200_GPUs": unconstrained_gpus,
                "Three_Year_TCO_USD_M": unconstrained_3yr_tco_m,
            },
            "OptionB_Binary_55_45_Router": {
                "Mean_Total_Output_Tokens": 2760,
                "Mean_E2EL_s": 16.8,
                "Hard_Benchmark_Accuracy_Pct": 92.1,
                "Fleet_H200_GPUs": 104,
                "Three_Year_TCO_USD_M": 8.19,
            },
            "OptionC_Single_Model_Thinking_Toggle": {
                "Mean_Total_Output_Tokens": 1850,
                "Mean_E2EL_s": 11.4,
                "Hard_Benchmark_Accuracy_Pct": 91.8,
                "Fleet_H200_GPUs": 72,
                "Three_Year_TCO_USD_M": 5.67,
            },
            "OptionD_3Tier_Router_Plus_Budgets_Plus_PRM_EarlyStop": {
                "Classifier_Latency_ms": 8.0,
                "Mean_CoT_Tokens": routed_prm_cot_tok,
                "Mean_Total_Output_Tokens": routed_prm_out_tok,
                "Output_Token_Reduction_Pct": round(
                    (1.0 - routed_prm_out_tok / unconstrained_out_tok) * 100.0, 1
                ),
                "Cluster_Decode_Tok_s": qps * routed_prm_out_tok,
                "Mean_E2EL_s": 5.8,
                "E2EL_Speedup_x": round(34.2 / 5.8, 2),
                "Hard_Benchmark_Accuracy_Pct": 92.8,
                "Fleet_H200_GPUs": routed_prm_gpus,
                "Three_Year_TCO_USD_M": routed_prm_3yr_tco_m,
                "Three_Year_Savings_USD_M": round(
                    unconstrained_3yr_tco_m - routed_prm_3yr_tco_m, 2
                ),
                "GPU_Reduction_Pct": round(
                    (1.0 - routed_prm_gpus / unconstrained_gpus) * 100.0, 1
                ),
            },
        },
    }


def main() -> None:
    results = evaluate_ttc_prm_cascade_router_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
