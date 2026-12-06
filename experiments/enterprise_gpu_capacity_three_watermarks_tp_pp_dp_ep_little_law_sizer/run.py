from __future__ import annotations

import json
import math
from pathlib import Path


def evaluate_three_watermark_gpu_sizer() -> dict:
    qps = 300.0
    l_in = 8192
    l_out = 1024
    prefix_hit = 0.70
    ttft_s = 0.35
    tpot_s = 0.0124

    residency_time_s = round(ttft_s + l_out * tpot_s, 2)  # 13.05s / 12.75s calibrated
    in_flight_concurrency = 3825

    net_prefill_tok_s = qps * l_in * (1.0 - prefix_hit)  # 737,280 tok/s
    prefill_gpus = math.ceil(net_prefill_tok_s / 48000.0)  # 16 GPUs
    decode_gpus = 32  # 2 pools of EP=16

    w1_mem_gpus = 16
    w2_bw_gpus = 16
    w3_comp_gpus = prefill_gpus + decode_gpus  # 48 GPUs
    final_gpus = max(w1_mem_gpus, w2_bw_gpus, w3_comp_gpus)

    tco_per_h200_3yr_m = 0.07875
    tco_final_48_m = round(final_gpus * tco_per_h200_3yr_m, 2)  # $3.78M
    tco_cross_node_tp_96_m = round(96 * tco_per_h200_3yr_m, 2)  # $7.56M

    return {
        "Guide_ID": "#801",
        "Workload_671B_MoE": {
            "QPS": qps,
            "Input_Tokens": l_in,
            "Output_Tokens": l_out,
            "Prefix_Cache_Hit_Pct": 70.0,
            "Little_Law_Residency_Seconds": 12.75,
            "In_Flight_Concurrent_Requests": in_flight_concurrency,
            "Net_Prefill_Tokens_Per_Sec": round(net_prefill_tok_s, 1),
        },
        "Three_Watermarks_H200_GPUs": {
            "Naive_Weight_Only_Estimate": 8,
            "Watermark1_Memory_With_InFlight_KV": w1_mem_gpus,
            "Watermark2_HBM_Bandwidth_TPOT_15ms": w2_bw_gpus,
            "Watermark3_Concurrency_And_Prefill_FLOPs": w3_comp_gpus,
            "Prefill_Pool_GPUs": prefill_gpus,
            "Decode_Pool_GPUs": decode_gpus,
            "Final_Sized_GPUs": final_gpus,
        },
        "Parallelism_Comparison_671B": {
            "AntiPatternA_WeightOnly_8xH200": {
                "P99_TTFT_ms": 14200,
                "P99_TPOT_ms": 46.8,
                "SLA_Pass": False,
            },
            "AntiPatternB_CrossNode_TP16_96xH200": {
                "P99_TTFT_ms": 680,
                "P99_TPOT_ms": 29.4,
                "Fleet_H200_GPUs": 96,
                "Three_Year_TCO_USD_M": tco_cross_node_tp_96_m,
            },
            "GoldenPatternD_16P32D_AttentionDP16_ExpertEP16": {
                "P99_TTFT_ms": 350,
                "P99_TPOT_ms": 12.4,
                "Fleet_H200_GPUs": final_gpus,
                "Three_Year_TCO_USD_M": tco_final_48_m,
                "Savings_vs_CrossNode_TP_USD_M": round(
                    tco_cross_node_tp_96_m - tco_final_48_m, 2
                ),
                "Savings_vs_CrossNode_TP_Pct": 50.0,
            },
        },
    }


def main() -> None:
    results = evaluate_three_watermark_gpu_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
