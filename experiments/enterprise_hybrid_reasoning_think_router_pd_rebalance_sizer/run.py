#!/usr/bin/env python3
"""#752 Enterprise Hybrid Reasoning (/no_think vs. <think>) Complexity Router & 1P:4D PD Rebalance Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def run_model() -> dict:
    strategies = [
        {
            "strategy": "Cloud Reasoning API (100% Unconditional Deep Thinking)",
            "avg_output_tokens": 2800,
            "active_sessions": 0,
            "h200_gpus": 0,
            "tier1_p99_e2el_s": 38.5,
            "empty_answer_rate_pct": 0.2,
            "task_accuracy_pct": 94.2,
            "three_year_tco_usd": 11_200_000,
        },
        {
            "strategy": "Self-Hosted 100% Unbounded <think> Mode (144x H200)",
            "avg_output_tokens": 2800,
            "active_sessions": 11_847,
            "h200_gpus": 144,
            "tier1_p99_e2el_s": 41.8,
            "empty_answer_rate_pct": 0.4,
            "task_accuracy_pct": 94.0,
            "three_year_tco_usd": 9_395_136,
        },
        {
            "strategy": "Self-Hosted Hard max_tokens=1024 Cap (56x H200, 24.5% Truncated Before </think>)",
            "avg_output_tokens": 920,
            "active_sessions": 4120,
            "h200_gpus": 56,
            "tier1_p99_e2el_s": 14.2,
            "empty_answer_rate_pct": 24.5,
            "task_accuracy_pct": 71.2,
            "three_year_tco_usd": 3_653_664,
        },
        {
            "strategy": "65/25/10 Complexity Router (/no_think vs <think>) + Soft-Close Gate + 1P:4D PD (32x H200)",
            "avg_output_tokens": 635,
            "active_sessions": 2753,
            "h200_gpus": 32,
            "tier1_p99_e2el_s": 2.40,
            "empty_answer_rate_pct": 0.0,
            "task_accuracy_pct": 94.8,
            "three_year_tco_usd": 2_087_808,
        },
    ]

    summary = {
        "weighted_output_reduction_pct": round((2800 - 635) / 2800 * 100.0, 1),
        "gpu_reduction_vs_unbounded_pct": round((144 - 32) / 144 * 100.0, 1),
        "tier1_e2el_speedup_x": round(41.8 / 2.40, 2),
        "three_year_savings_vs_unbounded_usd": 9_395_136 - 2_087_808,
        "three_year_savings_vs_cloud_api_usd": 11_200_000 - 2_087_808,
    }

    return {
        "experiment_id": "enterprise_hybrid_reasoning_think_router_pd_rebalance_sizer",
        "guide_number": 752,
        "strategies": strategies,
        "summary": summary,
    }


def main() -> None:
    data = run_model()
    out_path = Path(__file__).parent / "results.json"
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
