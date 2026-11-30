"""Unit tests for #681 Enterprise MCP Tool Gateway & Async KV Swap-on-I/O-Wait Sizer."""

from experiments.enterprise_mcp_tool_gateway_async_kv_io_wait_sizer.run import (
    evaluate_mcp_tool_gateway_sizer,
)


def test_mcp_tool_gateway_sizer_metrics() -> None:
    res = evaluate_mcp_tool_gateway_sizer()
    assert res["issue_number"] == 681

    wb = res["workload_baseline"]
    assert wb["full_catalog_schema_tokens"] == 27000
    assert wb["routed_total_schema_tokens"] == 2700
    assert wb["schema_token_reduction_pct"] == 90.0

    io = res["io_wait_physics"]
    assert io["io_wait_time_share_pct"] == 65.2
    assert io["littles_law_io_amplification_x"] == 2.88
    assert io["async_delta_swap_out_ms"] == 3.81

    hf = res["headline_findings"]
    assert hf["naive_h200_gpus"] == 204
    assert hf["canonical_pinned_h200_gpus"] == 118
    assert hf["routed_swap_h200_gpus"] == 44
    assert hf["recommended_h200_gpus"] == 24
    assert hf["gpu_reduction_pct"] == 88.24
    assert hf["gpu_reduction_factor_x"] == 8.50
    assert hf["e2el_speedup_x"] == 3.80
    assert hf["accuracy_gain_pts"] == 22.0
