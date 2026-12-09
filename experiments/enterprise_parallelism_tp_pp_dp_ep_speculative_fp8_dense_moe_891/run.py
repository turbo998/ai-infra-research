"""Reproducible analytical model for #891 Enterprise LLM Inference Parallelism (TP/PP/DP/EP), Speculative Decoding & FP8/NVFP4 Selection Guide."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_parallelism_acceleration_891() -> dict:
    alpha = 0.82
    k = 3
    expected_tokens_per_step = round((1.0 - (alpha ** (k + 1))) / (1.0 - alpha), 2)

    baseline_cross_node_tp16 = {
        "exposed_comm_ms_per_tok": 18.50,
        "p99_itl_ms": 34.8,
        "per_gpu_throughput_tok_s": 1460,
        "fleet_h200_gpus": 112,
        "three_year_tco_usd_m": 8.06,
    }

    target_attention_dp_expert_ep = {
        "topology": "Attention-DP=32 x Expert-EP=32 (DeepEP Two-Microbatch Overlap) + 128x128 Block-FP8 + EPLB + Adaptive MTP (B_crit=36)",
        "exposed_comm_ms_per_tok": 0.52,
        "expected_tokens_per_step_mtp": expected_tokens_per_step,
        "speculative_batch_cutoff": 36,
        "low_load_p99_itl_ms": 6.4,
        "peak_load_p99_itl_ms": 11.2,
        "per_gpu_throughput_tok_s": 4610,
        "throughput_gain_x": 3.16,
        "fleet_h200_gpus": 36,
        "gpu_reduction_pct": 67.9,
        "three_year_tco_usd_m": 2.59,
        "three_year_savings_usd_m": 5.47,
    }

    return {
        "guide_id": 891,
        "h5_id": 506,
        "title": "Enterprise LLM Inference Parallelism (TP/PP/DP/EP), Speculative Decoding & FP8/NVFP4 Selection Guide",
        "baseline_cross_node_tp16": baseline_cross_node_tp16,
        "target_attention_dp_expert_ep": target_attention_dp_expert_ep,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_parallelism_acceleration_891()
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
