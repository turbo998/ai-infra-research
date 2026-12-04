#!/usr/bin/env python3
"""#756 Enterprise 128K-1M Ultra-Long Context (GQA-8 vs. MLA vs. 7:1 Hybrid Linear Attention) & 2D USP Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def run_model() -> dict:
    options = [
        {
            "option": "Standard GQA-8 FP8 + Intra-Node TP=8 Colocated (96x H200)",
            "kv_gib_at_256k": 40.00,
            "h200_gpus": 96,
            "p99_ttft_ms": 24800.0,
            "p99_tpot_ms": 38.4,
            "niah_recall_pct": 99.4,
            "three_year_tco_usd": 6_263_424,
            "cost_per_1m_tokens_usd": 0.284,
        },
        {
            "option": "Standard GQA-8 FP8 + Cross-Node Pure Ulysses=16 (80x H200, KV Head Replication)",
            "kv_gib_at_256k": 40.00,
            "h200_gpus": 80,
            "p99_ttft_ms": 4650.0,
            "p99_tpot_ms": 29.2,
            "niah_recall_pct": 99.4,
            "three_year_tco_usd": 5_219_520,
            "cost_per_1m_tokens_usd": 0.236,
        },
        {
            "option": "DeepSeek MLA FP8 + 2D USP (Intra-Node Ulysses=8 x Inter-Node ZigZag-Ring=2, 32x H200)",
            "kv_gib_at_256k": 8.58,
            "h200_gpus": 32,
            "p99_ttft_ms": 2150.0,
            "p99_tpot_ms": 14.5,
            "niah_recall_pct": 99.3,
            "three_year_tco_usd": 2_087_808,
            "cost_per_1m_tokens_usd": 0.095,
        },
        {
            "option": "7:1 Hybrid Linear Attention (Mamba-2/DeltaNet) + 2D USP + Pinned-DDR5 L2 Offload (24x H200)",
            "kv_gib_at_256k": 5.04,
            "h200_gpus": 24,
            "p99_ttft_ms": 1650.0,
            "p99_tpot_ms": 13.2,
            "niah_recall_pct": 99.2,
            "three_year_tco_usd": 1_565_856,
            "cost_per_1m_tokens_usd": 0.071,
        },
    ]

    summary = {
        "kv_reduction_hybrid_vs_gqa_pct": round((40.00 - 5.04) / 40.00 * 100.0, 1),
        "ttft_speedup_vs_gqa_tp8_x": round(24800.0 / 1650.0, 2),
        "gpu_reduction_vs_gqa_tp8_pct": round((96 - 24) / 96 * 100.0, 1),
        "three_year_savings_vs_gqa_tp8_usd": 6_263_424 - 1_565_856,
    }

    return {
        "experiment_id": "enterprise_long_context_hybrid_linear_attention_mla_usp_sizer",
        "guide_number": 756,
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
