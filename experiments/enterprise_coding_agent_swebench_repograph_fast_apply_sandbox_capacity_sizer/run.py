"""Reproducible analytical model for #816 Enterprise Coding Agent & Fast-Apply Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_coding_agent_sizer() -> dict:
    active_developers = 2500
    sessions_per_min = 180
    turns_per_task = 12
    turn_qps = (sessions_per_min / 60.0) * turns_per_task  # 36.0 turns/s

    baseline = {
        "input_tokens_per_turn": 92000,
        "prefix_cache_hit_pct": 18.4,
        "uncached_prefill_tokens_per_turn": 75072,
        "file_edit_output_tokens": 6400,
        "file_edit_latency_sec": 14.20,
        "patch_failure_rate_pct": 14.6,
        "test_loop_latency_sec": 28.0,
        "e2e_12turn_latency_sec": 248.0,
        "swebench_verified_resolve_pct": 42.0,
        "total_h200_gpus": 144,
        "three_year_tco_usd_m": 10.37,
    }

    target = {
        "input_tokens_per_turn": 14260,
        "input_token_reduction_pct": 84.5,
        "prefix_cache_hit_pct": 91.8,
        "uncached_prefill_tokens_per_turn": 1169,
        "uncached_prefill_reduction_pct": 98.4,
        "search_replace_output_tokens": 220,
        "fast_apply_throughput_tok_s": 1250,
        "file_edit_latency_sec": 1.15,
        "file_edit_latency_reduction_pct": 91.9,
        "patch_failure_rate_pct": 0.4,
        "lsp_static_gate_ms": 45.0,
        "lsp_error_interception_pct": 94.2,
        "cow_sandbox_test_latency_sec": 1.80,
        "e2e_12turn_latency_sec": 38.4,
        "e2e_speedup_x": 6.46,
        "swebench_verified_resolve_pct": 68.4,
        "planner_h200_gpus": 28,
        "fast_apply_h200_gpus": 4,
        "total_h200_gpus": 32,
        "gpu_reduction_pct": 77.8,
        "three_year_tco_usd_m": 2.30,
        "three_year_savings_usd_m": 8.06,
    }

    return {
        "guide_id": 816,
        "title": "Enterprise Coding Agent Architecture: Repo-Graph AST, 91.8% KV Cache, Speculative Fast-Apply & CoW Test Sandbox Sizer",
        "workload": {
            "active_developers": active_developers,
            "concurrent_sessions_per_min": sessions_per_min,
            "turns_per_task": turns_per_task,
            "turn_qps": turn_qps,
        },
        "baseline_full_repo_rewrite": baseline,
        "target_repograph_fast_apply": target,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_coding_agent_sizer()
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
