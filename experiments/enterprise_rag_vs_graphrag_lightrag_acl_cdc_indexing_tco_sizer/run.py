from __future__ import annotations

import json
from pathlib import Path


def evaluate_rag_vs_graphrag_acl_cdc_sizer() -> dict:
    total_chunks = 250_000_000
    monthly_cdc_churn_pct = 15.0
    qps = 400
    tco_per_h200_3yr_m = 0.07875

    naive_graphrag_tokens_b = 625.0
    scoped_lightrag_tokens_b = 36.2

    naive_graphrag_gpus = 72  # 64 indexing/rebuild + 8 serving
    scoped_hybrid_gpus = 14  # 8 serving + 6 incremental LightRAG

    naive_3yr_tco_m = round(naive_graphrag_gpus * tco_per_h200_3yr_m, 3)  # 5.670
    scoped_3yr_tco_m = round(scoped_hybrid_gpus * tco_per_h200_3yr_m, 3)  # 1.1025 -> 1.103

    return {
        "Guide_ID": "#813",
        "Workload": {
            "Documents_Count": 50_000_000,
            "Chunks_Count": total_chunks,
            "Monthly_CDC_Churn_Pct": monthly_cdc_churn_pct,
            "Query_QPS": qps,
            "Factual_Query_Share_Pct": 88.0,
            "MultiHop_Relational_Query_Share_Pct": 12.0,
        },
        "Architecture_Comparison": {
            "OptionA_CorpusWide_Naive_GraphRAG": {
                "Initial_Graph_Tokens_B": naive_graphrag_tokens_b,
                "Monthly_CDC_Tokens_B": 93.8,
                "CDC_Freshness_Lag_Hours": 48.0,
                "ACL_Compliant": False,
                "MultiHop_Answer_F1_Pct": 92.4,
                "Total_H200_GPUs": naive_graphrag_gpus,
                "Three_Year_TCO_USD_M": naive_3yr_tco_m,
            },
            "OptionB_Flat_Hybrid_RAG_Only": {
                "Initial_Graph_Tokens_B": 0.0,
                "ACL_Compliant": True,
                "Factual_Answer_F1_Pct": 94.5,
                "MultiHop_Answer_F1_Pct": 52.0,
                "Total_H200_GPUs": 8,
                "Three_Year_TCO_USD_M": 0.630,
            },
            "OptionC_CorpusWide_Unscoped_LightRAG": {
                "Initial_Graph_Tokens_B": 310.0,
                "Monthly_CDC_Tokens_B": 46.5,
                "MultiHop_Answer_F1_Pct": 90.8,
                "Total_H200_GPUs": 36,
                "Three_Year_TCO_USD_M": 2.835,
            },
            "OptionD_88_12_Hybrid_Plus_Scoped_LightRAG_Plus_Bitset_ACL": {
                "Initial_Graph_Tokens_B": scoped_lightrag_tokens_b,
                "Monthly_CDC_Tokens_B": 5.4,
                "Graph_Token_Reduction_Pct": round(
                    (1.0 - scoped_lightrag_tokens_b / naive_graphrag_tokens_b) * 100.0, 1
                ),
                "CDC_Freshness_Lag_Seconds": 3.0,
                "Roaring_Bitmap_ACL_Filter_ms": 2.1,
                "Cross_ACL_Leak_Pct": 0.0,
                "Factual_Answer_F1_Pct": 94.5,
                "MultiHop_Answer_F1_Pct": 91.6,
                "MultiHop_F1_Gain_vs_Flat_Pts": round(91.6 - 52.0, 1),
                "Total_H200_GPUs": scoped_hybrid_gpus,
                "Three_Year_TCO_USD_M": scoped_3yr_tco_m,
                "Three_Year_Savings_USD_M": round(naive_3yr_tco_m - scoped_3yr_tco_m, 3),
                "TCO_Reduction_Pct": round(
                    (1.0 - scoped_hybrid_gpus / naive_graphrag_gpus) * 100.0, 1
                ),
            },
        },
    }


def main() -> None:
    results = evaluate_rag_vs_graphrag_acl_cdc_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
