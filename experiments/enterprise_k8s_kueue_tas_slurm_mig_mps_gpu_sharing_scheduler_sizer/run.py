from __future__ import annotations

import json
from pathlib import Path


def evaluate_k8s_kueue_tas_mig_sizer() -> dict:
    daytime_llm_serving_gpus = 160
    small_microservices_count = 30
    whole_gpu_small_pool = 32
    mig_gpu_small_pool = 6
    hot_spare_gpus = 2
    nighttime_training_gpus = 96

    siloed_total_gpus = daytime_llm_serving_gpus + whole_gpu_small_pool + nighttime_training_gpus  # 288
    unified_tas_mig_gpus = daytime_llm_serving_gpus + mig_gpu_small_pool + hot_spare_gpus  # 168

    tco_per_h200_3yr_m = 0.07875
    siloed_3yr_tco_m = round(siloed_total_gpus * tco_per_h200_3yr_m, 2)  # $22.68M
    unified_3yr_tco_m = round(unified_tas_mig_gpus * tco_per_h200_3yr_m, 2)  # $13.23M

    return {
        "Guide_ID": "#793",
        "Small_Model_BinPacking_30_Services": {
            "Whole_GPU_Fleet_H200": whole_gpu_small_pool,
            "Whole_GPU_HBM_Util_Pct": 11.4,
            "Time_Slicing_P99_ms": 68.0,
            "Time_Slicing_Blast_Radius_Pct": 100.0,
            "CUDA_MPS_P99_ms": 9.5,
            "CUDA_MPS_Blast_Radius_Pct": 100.0,
            "Hardware_MIG_Fleet_H200": mig_gpu_small_pool,
            "Hardware_MIG_P99_ms": 8.4,
            "Hardware_MIG_Blast_Radius_Pct": 0.0,
            "MIG_GPU_Reduction_Pct": round((1.0 - mig_gpu_small_pool / whole_gpu_small_pool) * 100.0, 1),
            "MIG_3Yr_Savings_USD_M": round(
                (whole_gpu_small_pool - mig_gpu_small_pool) * tco_per_h200_3yr_m, 2
            ),
        },
        "Cluster_Orchestration_Comparison": {
            "OptionA_Siloed_Slurm_And_K8s": {
                "Training_MFU_Pct": 91.2,
                "Cluster_24h_Util_Pct": 44.2,
                "Total_H200_GPUs": siloed_total_gpus,
                "Three_Year_TCO_USD_M": siloed_3yr_tco_m,
            },
            "OptionB_Default_K8s_TimeSlicing": {
                "Training_MFU_Pct": 56.0,
                "Cluster_24h_Util_Pct": 58.0,
                "Total_H200_GPUs": 240,
                "Three_Year_TCO_USD_M": 18.90,
            },
            "OptionC_K8s_PodGroup_MPS": {
                "Training_MFU_Pct": 62.5,
                "Cluster_24h_Util_Pct": 64.5,
                "Total_H200_GPUs": 224,
                "Three_Year_TCO_USD_M": 17.64,
            },
            "OptionD_K8s_Kueue_TAS_Tidal_Plus_DRA_MIG": {
                "Training_MFU_Pct": 91.5,
                "Cluster_24h_Util_Pct": 88.6,
                "Nighttime_Reclaimed_Serving_GPUs": 112,
                "Total_H200_GPUs": unified_tas_mig_gpus,
                "Three_Year_TCO_USD_M": unified_3yr_tco_m,
                "Fleet_Reduction_GPUs": siloed_total_gpus - unified_tas_mig_gpus,
                "Fleet_Reduction_Pct": round(
                    (1.0 - unified_tas_mig_gpus / siloed_total_gpus) * 100.0, 1
                ),
                "Three_Year_Net_Savings_USD_M": round(siloed_3yr_tco_m - unified_3yr_tco_m, 2),
            },
        },
    }


def main() -> None:
    results = evaluate_k8s_kueue_tas_mig_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
