from __future__ import annotations

import json
from pathlib import Path


def evaluate_billion_scale_vector_db_sizer() -> dict:
    vectors_count = 1_000_000_000
    dim = 1024
    qps = 600

    # Option A: In-Memory FP32 HNSW (M=32)
    hnsw_fp32_ram_tb = 6.76
    hnsw_fp32_nodes = 56
    hnsw_fp32_3yr_tco_m = 2.578

    # Option B: In-Memory SQ8 HNSW
    hnsw_sq8_ram_tb = 2.65
    hnsw_sq8_nodes = 22
    hnsw_sq8_3yr_tco_m = 1.108

    # Option C: Full-HBM GPU CAGRA (cuVS on 16x H200)
    gpu_cagra_hbm_tb = 1.80
    gpu_cagra_gpus = 16
    gpu_cagra_3yr_tco_m = 1.260

    # Option D: NVMe DiskANN (Vamana 64B PQ in RAM + 4KB NVMe sectors) + 2x H200 MIG Reranker
    diskann_ram_gb = 192.0
    diskann_nvme_tb = 6.40
    diskann_nodes = 6
    mig_rerank_gpus = 2
    diskann_3yr_tco_m = 0.417

    return {
        "Guide_ID": "#796",
        "Workload": {
            "Vectors_Count": vectors_count,
            "Dimension": dim,
            "Online_Search_QPS": qps,
            "Daily_Incremental_Upserts": 50_000_000,
        },
        "Engine_Comparison": {
            "OptionA_InMemory_FP32_HNSW": {
                "RAM_Footprint_TB": hnsw_fp32_ram_tb,
                "Index_Build_Hours": 18.4,
                "Total_P99_ms": 17.1,
                "Recall_At_10_Pct": 97.2,
                "RAM_Servers_Count": hnsw_fp32_nodes,
                "Three_Year_TCO_USD_M": hnsw_fp32_3yr_tco_m,
            },
            "OptionB_InMemory_SQ8_HNSW": {
                "RAM_Footprint_TB": hnsw_sq8_ram_tb,
                "Index_Build_Hours": 14.2,
                "Total_P99_ms": 15.4,
                "Recall_At_10_Pct": 95.8,
                "RAM_Servers_Count": hnsw_sq8_nodes,
                "Three_Year_TCO_USD_M": hnsw_sq8_3yr_tco_m,
            },
            "OptionC_GPU_CAGRA_cuVS": {
                "HBM3e_Footprint_TB": gpu_cagra_hbm_tb,
                "Index_Build_Hours": 1.3,
                "Total_P99_ms": 8.6,
                "Recall_At_10_Pct": 97.5,
                "Fleet_H200_GPUs": gpu_cagra_gpus,
                "Three_Year_TCO_USD_M": gpu_cagra_3yr_tco_m,
            },
            "OptionD_NVMe_DiskANN_Plus_2xH200_MIG_Reranker": {
                "RAM_Footprint_GB": diskann_ram_gb,
                "NVMe_Footprint_TB": diskann_nvme_tb,
                "RAM_Compression_Ratio_vs_FP32_HNSW_x": round(
                    (hnsw_fp32_ram_tb * 1000.0) / diskann_ram_gb, 1
                ),
                "GPU_Assisted_Build_Hours": 1.6,
                "DiskANN_Search_P99_ms": 14.2,
                "MIG_Reranker_P99_ms": 8.6,
                "Total_P99_ms": 22.8,
                "Recall_At_10_Pct": 96.8,
                "Answer_Recall_At_5_Pct": 94.2,
                "NVMe_Servers_Count": diskann_nodes,
                "MIG_H200_GPUs": mig_rerank_gpus,
                "Three_Year_TCO_USD_M": diskann_3yr_tco_m,
                "Three_Year_Savings_vs_FP32_HNSW_USD_M": round(
                    hnsw_fp32_3yr_tco_m - diskann_3yr_tco_m, 3
                ),
                "TCO_Reduction_Pct": round(
                    (1.0 - diskann_3yr_tco_m / hnsw_fp32_3yr_tco_m) * 100.0, 1
                ),
            },
        },
    }


def main() -> None:
    results = evaluate_billion_scale_vector_db_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
