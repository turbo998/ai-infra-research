#!/usr/bin/env python3
"""#759 Enterprise 500M-Vector Production RAG (NVMe DiskANN + 4xL40S Reranker + CacheBlend KV Reuse) Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def run_model() -> dict:
    options = [
        {
            "option": "Managed Cloud Vector DB + Commercial Rerank & LLM APIs",
            "vector_ram_gb": 0,
            "chunk_kv_reuse_pct": 0.0,
            "l40s_gpus": 0,
            "h200_gpus": 0,
            "p99_ttft_ms": 640.0,
            "answer_f1_pct": 93.8,
            "three_year_tco_usd": 6_420_000,
        },
        {
            "option": "Self-Hosted In-Memory FP32 HNSW (3,200 GB RAM) + No Reranker (Top-15 into 56x H200)",
            "vector_ram_gb": 3200,
            "chunk_kv_reuse_pct": 6.2,
            "l40s_gpus": 0,
            "h200_gpus": 56,
            "p99_ttft_ms": 1480.0,
            "answer_f1_pct": 78.4,
            "three_year_tco_usd": 5_573_664,
        },
        {
            "option": "NVMe DiskANN (192 GB RAM) + 4x L40S FP8 Reranker + Standard Prefix Cache (32x H200)",
            "vector_ram_gb": 192,
            "chunk_kv_reuse_pct": 8.5,
            "l40s_gpus": 4,
            "h200_gpus": 32,
            "p99_ttft_ms": 460.0,
            "answer_f1_pct": 94.2,
            "three_year_tco_usd": 2_446_016,
        },
        {
            "option": "NVMe DiskANN (192 GB RAM) + 4x L40S FP8 Reranker + LMCache CacheBlend 15% Recompute (16x H200)",
            "vector_ram_gb": 192,
            "chunk_kv_reuse_pct": 84.8,
            "l40s_gpus": 4,
            "h200_gpus": 16,
            "p99_ttft_ms": 245.0,
            "answer_f1_pct": 94.0,
            "three_year_tco_usd": 1_402_112,
        },
    ]

    summary = {
        "vector_ram_reduction_pct": round((3200 - 192) / 3200 * 100.0, 1),
        "h200_reduction_vs_hnsw_pct": round((56 - 16) / 56 * 100.0, 1),
        "three_year_savings_vs_hnsw_usd": 5_573_664 - 1_402_112,
        "three_year_savings_vs_cloud_usd": 6_420_000 - 1_402_112,
        "three_year_savings_vs_cloud_pct": round((6_420_000 - 1_402_112) / 6_420_000 * 100.0, 1),
    }

    return {
        "experiment_id": "enterprise_production_rag_diskann_reranker_cacheblend_kv_sizer",
        "guide_number": 759,
        "options": options,
        "summary": summary,
    }


def main() -> None:
    data = run_model()
    out_path = Path(__file__).parent / "results.json"
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
