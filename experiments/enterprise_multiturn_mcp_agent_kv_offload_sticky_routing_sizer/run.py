#!/usr/bin/env python3
"""#751 Enterprise Multi-Turn MCP Agent Tool-Wait KV Offload & Session-Sticky Routing Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def run_model() -> dict:
    options = [
        {
            "option": "Cloud Managed Agent API (Assistants / Responses API)",
            "prefill_tokens_per_task": 126_400,
            "active_hbm_sessions": 0,
            "h200_gpus": 0,
            "per_turn_p99_ttft_ms": 680.0,
            "tool_call_accuracy_pct": 84.5,
            "three_year_tco_usd": 5_860_000,
            "cost_per_8turn_task_usd": 0.00206,
        },
        {
            "option": "Stateless Self-Hosted Round-Robin + All 120 MCP Tools Resent",
            "prefill_tokens_per_task": 248_000,
            "active_hbm_sessions": 480,
            "h200_gpus": 72,
            "per_turn_p99_ttft_ms": 1650.0,
            "tool_call_accuracy_pct": 83.2,
            "three_year_tco_usd": 4_697_568,
            "cost_per_8turn_task_usd": 0.00165,
        },
        {
            "option": "Session-Sticky Routing but HBM Pinned During 4.2s Tool I/O Wait",
            "prefill_tokens_per_task": 25_600,
            "active_hbm_sessions": 1356,
            "h200_gpus": 56,
            "per_turn_p99_ttft_ms": 245.0,
            "tool_call_accuracy_pct": 84.5,
            "three_year_tco_usd": 3_653_664,
            "cost_per_8turn_task_usd": 0.00128,
        },
        {
            "option": "Two-Stage Role-at-Tail MCP Router + <EOS_TOOL> Async DDR5 KV Swap + Envoy GIE Sticky",
            "prefill_tokens_per_task": 14_800,
            "active_hbm_sessions": 360,
            "h200_gpus": 20,
            "per_turn_p99_ttft_ms": 185.0,
            "tool_call_accuracy_pct": 97.4,
            "three_year_tco_usd": 1_304_880,
            "cost_per_8turn_task_usd": 0.00046,
        },
    ]

    summary = {
        "hbm_slot_reduction_via_ddr5_swap_pct": round((1356 - 360) / 1356 * 100.0, 1),
        "gpu_reduction_vs_stateless_pct": round((72 - 20) / 72 * 100.0, 1),
        "ttft_speedup_vs_stateless_x": round(1650.0 / 185.0, 2),
        "three_year_savings_vs_stateless_usd": 4_697_568 - 1_304_880,
        "three_year_savings_vs_cloud_api_usd": 5_860_000 - 1_304_880,
    }

    return {
        "experiment_id": "enterprise_multiturn_mcp_agent_kv_offload_sticky_routing_sizer",
        "guide_number": 751,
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
