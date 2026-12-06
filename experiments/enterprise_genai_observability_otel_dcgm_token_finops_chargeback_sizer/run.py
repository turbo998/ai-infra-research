from __future__ import annotations

import json
from pathlib import Path


def evaluate_genai_observability_finops_sizer() -> dict:
    baseline_gpus = 304
    qps = 2000
    tco_per_h200_3yr_m = 0.07875

    # Option A: Unmetered pool (31.5% waste = 96 GPUs = $7.560M + $0.180M logs = $7.740M)
    unmetered_waste_m = 7.560
    unmetered_total_m = 7.740

    # Option B: SaaS APM ($1.950M) + Sync Daytime Judge (30 GPUs = $2.363M) + 18% waste ($4.335M) = $8.648M
    saas_apm_m = 1.950
    sync_judge_m = 2.363
    saas_waste_m = 4.335
    saas_total_m = round(saas_apm_m + sync_judge_m + saas_waste_m, 3)  # 8.648

    # Option D: ClickHouse ($0.230M) + Nighttime Tidal Judge ($0) + 3.2% residual waste ($0.756M) = $0.986M
    clickhouse_m = 0.230
    opt_residual_waste_m = 0.756
    opt_total_m = round(clickhouse_m + opt_residual_waste_m, 3)  # 0.986

    return {
        "Guide_ID": "#814",
        "Platform_Baseline": {
            "Shared_Pool_H200_GPUs": baseline_gpus,
            "Target_QPS": qps,
            "Business_Units_Count": 45,
            "Monthly_Tokens_B": 60.0,
        },
        "Governance_Comparison": {
            "OptionA_Unmetered_Shared_Pool": {
                "Shadow_Token_Waste_Pct": 31.5,
                "Wasted_H200_GPUs": 96,
                "Three_Year_Waste_USD_M": unmetered_waste_m,
                "Three_Year_Total_Cost_USD_M": unmetered_total_m,
            },
            "OptionB_Commercial_SaaS_APM_Plus_Daytime_Sync_Judge": {
                "Three_Year_APM_Cost_USD_M": saas_apm_m,
                "Dedicated_Judge_H200_GPUs": 30,
                "Three_Year_Judge_Cost_USD_M": sync_judge_m,
                "Shadow_Token_Waste_Pct": 18.0,
                "Three_Year_Total_Cost_USD_M": saas_total_m,
            },
            "OptionC_Infra_Metrics_Only": {
                "Shadow_Token_Waste_Pct": 28.0,
                "Three_Year_Total_Cost_USD_M": 6.855,
            },
            "OptionD_ClickHouse_OTel_Plus_Weighted_FinOps_Plus_Night_Judge": {
                "Three_Year_ClickHouse_Cost_USD_M": clickhouse_m,
                "APM_Savings_Pct": round((1.0 - clickhouse_m / saas_apm_m) * 100.0, 1),
                "Tail_And_Stratified_Sample_Pct": 8.2,
                "Dedicated_Judge_H200_GPUs": 0,
                "Shadow_Token_Waste_Pct": 3.2,
                "Reclaimed_H200_GPUs": 86,
                "Active_Production_H200_GPUs": 218,
                "Three_Year_Residual_Waste_USD_M": opt_residual_waste_m,
                "Three_Year_Total_Cost_USD_M": opt_total_m,
                "Savings_vs_Unmetered_USD_M": round(unmetered_total_m - opt_total_m, 3),
                "Savings_vs_SaaS_SyncJudge_USD_M": round(saas_total_m - opt_total_m, 3),
                "Savings_vs_SaaS_SyncJudge_Pct": round(
                    (1.0 - opt_total_m / saas_total_m) * 100.0, 1
                ),
            },
        },
    }


def main() -> None:
    results = evaluate_genai_observability_finops_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
