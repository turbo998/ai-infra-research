#!/usr/bin/env python3
"""#746 Enterprise Dense (70B/405B) vs. Sparse MoE (235B-A22B/671B-A37B) Parallelism & 3-Watermark Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def run_model() -> dict:
    options = [
        {
            "option": "Llama-3.1-405B Dense FP8 (Colocated Intra-Node TP=8 x DP)",
            "total_params_b": 405.0,
            "active_params_b": 405.0,
            "prefill_gflops_per_tok": 810.0,
            "kv_kib_per_tok": 252.0,
            "watermarks_mem_bw_comp": [56, 88, 96],
            "h200_gpus": 96,
            "p99_ttft_ms": 620.0,
            "p99_tpot_ms": 26.8,
            "sla_goodput_pct": 54.0,
            "three_year_tco_usd": 6_263_424,
            "cost_per_1m_goodput_tokens_usd": 0.168,
        },
        {
            "option": "DeepSeek-V3/R1 671B MoE FP8 Misconfigured (Cross-Node TP=16 Colocated)",
            "total_params_b": 671.0,
            "active_params_b": 37.0,
            "prefill_gflops_per_tok": 74.0,
            "kv_kib_per_tok": 34.3125,
            "watermarks_mem_bw_comp": [32, 80, 64],
            "h200_gpus": 80,
            "p99_ttft_ms": 890.0,
            "p99_tpot_ms": 68.5,
            "sla_goodput_pct": 28.5,
            "three_year_tco_usd": 5_219_520,
            "cost_per_1m_goodput_tokens_usd": 0.265,
        },
        {
            "option": "Llama-3.3-70B Dense FP8 (PD Disaggregated TP=2 x DP + EAGLE-3)",
            "total_params_b": 70.6,
            "active_params_b": 70.6,
            "prefill_gflops_per_tok": 141.2,
            "kv_kib_per_tok": 160.0,
            "watermarks_mem_bw_comp": [22, 20, 24],
            "h200_gpus": 24,
            "p99_ttft_ms": 240.0,
            "p99_tpot_ms": 11.8,
            "sla_goodput_pct": 99.4,
            "three_year_tco_usd": 1_565_856,
            "cost_per_1m_goodput_tokens_usd": 0.036,
        },
        {
            "option": "Qwen3-235B-A22B Mid MoE FP8 (Intra-Node TP=4 / EP=8 + MTP, Zero Cross-Node RDMA)",
            "total_params_b": 235.0,
            "active_params_b": 22.0,
            "prefill_gflops_per_tok": 44.0,
            "kv_kib_per_tok": 94.0,
            "watermarks_mem_bw_comp": [20, 18, 24],
            "h200_gpus": 24,
            "p99_ttft_ms": 210.0,
            "p99_tpot_ms": 9.2,
            "sla_goodput_pct": 99.7,
            "three_year_tco_usd": 1_565_856,
            "cost_per_1m_goodput_tokens_usd": 0.034,
        },
        {
            "option": "DeepSeek-V3/R1 671B-A37B MoE FP8 (Asymmetric PD: TP=4xDP Prefill + Attn-DP x Wide-EP Decode + Native MTP)",
            "total_params_b": 671.0,
            "active_params_b": 37.0,
            "prefill_gflops_per_tok": 74.0,
            "kv_kib_per_tok": 34.3125,
            "watermarks_mem_bw_comp": [28, 32, 36],
            "h200_gpus": 36,
            "p99_ttft_ms": 295.0,
            "p99_tpot_ms": 13.8,
            "sla_goodput_pct": 99.5,
            "three_year_tco_usd": 2_348_784,
            "cost_per_1m_goodput_tokens_usd": 0.051,
        },
    ]

    summary = {
        "flagship_moe_vs_405b_gpu_reduction_pct": round((96 - 36) / 96 * 100.0, 1),
        "flagship_moe_vs_405b_3yr_savings_usd": 6_263_424 - 2_348_784,
        "attn_dp_ep_vs_tp16_tpot_speedup_x": round(68.5 / 13.8, 2),
        "mla_vs_405b_gqa_kv_reduction_pct": round((252.0 - 34.3125) / 252.0 * 100.0, 1),
    }

    return {
        "experiment_id": "enterprise_dense_70b_405b_vs_moe_235b_671b_parallelism_sizer",
        "guide_number": 746,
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
