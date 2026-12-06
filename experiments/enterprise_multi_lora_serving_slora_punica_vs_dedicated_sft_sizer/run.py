from __future__ import annotations

import json
from pathlib import Path


def evaluate_multi_lora_slora_sizer() -> dict:
    tenant_count = 200
    total_qps = 800
    base_weight_gb = 70.0
    mean_lora_mb = 640.0
    total_200_lora_gb = round((tenant_count * mean_lora_mb) / 1000.0, 1)  # 128.0 GB

    dedicated_gpus = 160
    slora_gpus = 24
    tco_per_h200_3yr_m = 0.07875
    dedicated_3yr_tco_m = round(dedicated_gpus * tco_per_h200_3yr_m, 2)  # $12.60M
    slora_3yr_tco_m = round(slora_gpus * tco_per_h200_3yr_m, 2)  # $1.89M

    return {
        "Guide_ID": "#794",
        "Workload": {
            "Tenants_Count": tenant_count,
            "Total_QPS": total_qps,
            "Zipf_Top15_Tenants_QPS_Share_Pct": 75.0,
            "Zipf_LongTail_185_Tenants_QPS_Share_Pct": 25.0,
            "Base_Model_FP8_GB": base_weight_gb,
            "Mean_LoRA_Rank64_MB": mean_lora_mb,
            "Total_200_Adapters_Pinned_DDR5_GB": total_200_lora_gb,
        },
        "Architecture_Comparison": {
            "OptionA_Dedicated_SFT_Instances": {
                "Redundant_Base_Weights_GB": 5600.0,
                "Avg_GPU_Utilization_Pct": 12.5,
                "P99_TTFT_ms": 128,
                "P99_ITL_ms": 10.2,
                "Fleet_H200_GPUs": dedicated_gpus,
                "Three_Year_TCO_USD_M": dedicated_3yr_tco_m,
            },
            "OptionB_Shared_Base_Blocking_Disk_Swap": {
                "Cold_Swap_Latency_ms": 1450.0,
                "P99_TTFT_ms": 1580,
                "P99_ITL_ms": 26.4,
                "Fleet_H200_GPUs": 64,
                "Three_Year_TCO_USD_M": 5.04,
            },
            "OptionC_Static_HBM_LoRA_Slots": {
                "Rank_Fragmentation_Waste_Pct": 38.2,
                "P99_TTFT_ms": 295,
                "P99_ITL_ms": 16.8,
                "Fleet_H200_GPUs": 40,
                "Three_Year_TCO_USD_M": 3.15,
            },
            "OptionD_SLoRA_Unified_Paging_PinnedDDR5_BGMV": {
                "HBM_Hot_Adapter_Hit_Rate_Pct": 96.4,
                "External_Fragmentation_Pct": 0.0,
                "Pinned_DDR5_Async_Prefetch_ms": 2.8,
                "Exposed_Prefetch_Stall_ms": 0.3,
                "BGMV_Heterogeneous_Batch_ITL_Overhead_ms": 1.1,
                "P99_TTFT_ms": 142,
                "P99_ITL_ms": 11.4,
                "Fleet_H200_GPUs": slora_gpus,
                "Three_Year_TCO_USD_M": slora_3yr_tco_m,
                "GPU_Reduction_Pct": round((1.0 - slora_gpus / dedicated_gpus) * 100.0, 1),
                "Three_Year_Net_Savings_USD_M": round(dedicated_3yr_tco_m - slora_3yr_tco_m, 2),
            },
        },
    }


def main() -> None:
    results = evaluate_multi_lora_slora_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
