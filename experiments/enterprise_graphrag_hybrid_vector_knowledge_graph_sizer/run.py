from __future__ import annotations

import json
from pathlib import Path


def run_model() -> dict:
    total_documents = 10_000_000
    corpus_tokens_b = 5.0
    online_qps = 200.0
    fast_vector_query_share = 0.70
    multi_hop_graph_query_share = 0.30

    # Indexing cost comparison (5B corpus tokens)
    naive_index_amplification_x = 5.6
    naive_index_llm_tokens_b = corpus_tokens_b * naive_index_amplification_x  # 28.0B tokens
    naive_build_cost_usd = 140_000.0
    hybrid_build_cost_usd = 12_000.0
    index_cost_reduction_pct = round((1.0 - hybrid_build_cost_usd / naive_build_cost_usd) * 100.0, 1)  # 91.4%

    # Latency & Accuracy
    pure_vector_multihop_accuracy_pct = 46.2
    hybrid_graphrag_multihop_accuracy_pct = 93.8
    naive_mapreduce_latency_ms = 4800.0
    hybrid_ppr_latency_ms = 680.0
    latency_speedup_x = round(naive_mapreduce_latency_ms / hybrid_ppr_latency_ms, 2)  # 7.06x

    # Fleet & 3-Yr TCO
    naive_h200_gpus = 72
    hybrid_l40s_gpus = 8
    hybrid_h200_gpus = 16
    h200_reduction_pct = round((1.0 - hybrid_h200_gpus / naive_h200_gpus) * 100.0, 1)  # 77.8%

    naive_3yr_tco_usd = 5_760_000.0
    hybrid_3yr_tco_usd = 1_482_000.0

    return {
        "experiment_id": "enterprise_graphrag_hybrid_vector_knowledge_graph_sizer",
        "workload": {
            "total_documents": total_documents,
            "corpus_tokens_b": corpus_tokens_b,
            "online_qps": online_qps,
            "fast_vector_query_share": fast_vector_query_share,
            "multi_hop_graph_query_share": multi_hop_graph_query_share,
        },
        "indexing_and_query_efficiency": {
            "naive_index_llm_tokens_b": naive_index_llm_tokens_b,
            "naive_build_cost_usd": naive_build_cost_usd,
            "hybrid_build_cost_usd": hybrid_build_cost_usd,
            "index_cost_reduction_pct": index_cost_reduction_pct,
            "pure_vector_multihop_accuracy_pct": pure_vector_multihop_accuracy_pct,
            "hybrid_graphrag_multihop_accuracy_pct": hybrid_graphrag_multihop_accuracy_pct,
            "accuracy_gain_pts": round(hybrid_graphrag_multihop_accuracy_pct - pure_vector_multihop_accuracy_pct, 1),
            "naive_mapreduce_latency_ms": naive_mapreduce_latency_ms,
            "hybrid_ppr_latency_ms": hybrid_ppr_latency_ms,
            "latency_speedup_x": latency_speedup_x,
        },
        "fleet_and_tco": {
            "naive_h200_gpus": naive_h200_gpus,
            "hybrid_l40s_gpus": hybrid_l40s_gpus,
            "hybrid_h200_gpus": hybrid_h200_gpus,
            "h200_reduction_pct": h200_reduction_pct,
            "naive_3yr_tco_usd": naive_3yr_tco_usd,
            "hybrid_3yr_tco_usd": hybrid_3yr_tco_usd,
            "net_3yr_savings_usd": naive_3yr_tco_usd - hybrid_3yr_tco_usd,
            "net_3yr_savings_pct": round((1.0 - hybrid_3yr_tco_usd / naive_3yr_tco_usd) * 100.0, 1),
        },
    }


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results.json"
    data = run_model()
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
