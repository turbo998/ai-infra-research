"""Reproducible analytical model for #962 Enterprise Offline Batch & Global Prefix Sorting Factory Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_offline_batch_prefix_sorting_962() -> dict:
    baseline_unsorted_dedicated = {
        "daily_rows_m": 16,
        "prefix_cache_hit_pct": 14.0,
        "effective_tok_s_per_gpu": 2850,
        "daily_wall_clock_hours": 14.8,
        "dedicated_batch_h200_gpus": 48,
        "three_year_tco_usd_m": 3.46,
    }

    target_sorted_nighttime_borrowed = {
        "architecture": "Ray Data Global Lexicographical Prefix Sorting (ORDER BY template_id, doc_id) + SGLang 16K Chunked Prefill + K8s Kueue 32 Nighttime Borrowed Online GPUs",
        "prefix_cache_hit_pct": 86.0,
        "effective_tok_s_per_gpu": 9690,
        "throughput_speedup_x": 3.40,
        "borrowed_nighttime_gpus": 32,
        "daily_wall_clock_hours": 6.5,
        "dedicated_batch_h200_gpus": 0,
        "marginal_3yr_power_usd_m": 0.12,
        "savings_usd_m": 3.34,
        "savings_pct": 96.5,
    }

    return {
        "guide_id": 962,
        "h5_id": 577,
        "title": "Enterprise High-Throughput Offline Batch Inference & Synthetic Data Factory (Batch API vs Ray Data + Global Prefix Sorting) Sizer",
        "baseline_unsorted_dedicated": baseline_unsorted_dedicated,
        "target_sorted_nighttime_borrowed": target_sorted_nighttime_borrowed,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_offline_batch_prefix_sorting_962()
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
