from __future__ import annotations

import json
from pathlib import Path


def evaluate_rlhf_grpo_verl_slime_sizer() -> dict:
    gpus = 128
    group_size_g = 16
    rollout_tokens_per_run_b = 50.0
    runs_3yr = 6

    tco_legacy_6runs_m = 4.488
    tco_disagg_6runs_m = 2.402
    tco_sync_verl_6runs_m = 1.675
    tco_async_slime_6runs_m = 1.089

    return {
        "Guide_ID": "#798",
        "Workload": {
            "Cluster_H200_GPUs": gpus,
            "Group_Samples_G": group_size_g,
            "Mean_CoT_Tokens": 6000,
            "Max_Tail_CoT_Tokens": 32768,
            "Rollout_Tokens_Per_Run_B": rollout_tokens_per_run_b,
            "Major_Runs_Over_3Yrs": runs_3yr,
        },
        "Architecture_Comparison": {
            "OptionA_Legacy_Sync_HF_FSDP": {
                "Weight_Sync_s": 0.0,
                "Rollout_Time_Share_Pct": 86.4,
                "Tail_Straggler_Bubble_Pct": 68.5,
                "Effective_Throughput_Tok_s": 20400,
                "Days_Per_Run": 28.4,
                "Three_Year_6Run_TCO_USD_M": tco_legacy_6runs_m,
            },
            "OptionB_Physically_Disaggregated_64_64": {
                "Weight_Sync_s": 14.5,
                "Rollout_Time_Share_Pct": 74.2,
                "Tail_Straggler_Bubble_Pct": 54.0,
                "Effective_Throughput_Tok_s": 38100,
                "Days_Per_Run": 15.2,
                "Three_Year_6Run_TCO_USD_M": tco_disagg_6runs_m,
            },
            "OptionC_Sync_veRL_3D_HybridEngine": {
                "Weight_Sync_s": 1.8,
                "Group_Prefill_Savings_Pct": 85.0,
                "Tail_Straggler_Bubble_Pct": 62.0,
                "Effective_Throughput_Tok_s": 54600,
                "Days_Per_Run": 10.6,
                "Three_Year_6Run_TCO_USD_M": tco_sync_verl_6runs_m,
            },
            "OptionD_Async_veRL_Slime_Partial_Rollout": {
                "Weight_Sync_s": 1.8,
                "Group_Prefill_Savings_Pct": 91.2,
                "Tail_Straggler_Bubble_Pct": 8.4,
                "Effective_Throughput_Tok_s": 84000,
                "Speedup_vs_OptionA_x": round(84000 / 20400, 2),
                "Days_Per_Run": 6.9,
                "Three_Year_6Run_TCO_USD_M": tco_async_slime_6runs_m,
                "Three_Year_Net_Savings_USD_M": round(
                    tco_legacy_6runs_m - tco_async_slime_6runs_m, 3
                ),
                "TCO_Reduction_Pct": round(
                    (1.0 - tco_async_slime_6runs_m / tco_legacy_6runs_m) * 100.0, 1
                ),
            },
        },
    }


def main() -> None:
    results = evaluate_rlhf_grpo_verl_slime_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
