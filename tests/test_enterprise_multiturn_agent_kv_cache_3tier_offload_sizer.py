from __future__ import annotations

from experiments.enterprise_multiturn_agent_kv_cache_3tier_offload_sizer.run import (
    simulate_multiturn_agent_kv_3tier_offload,
)


def test_multiturn_agent_kv_3tier_offload_sizer() -> None:
    res = simulate_multiturn_agent_kv_3tier_offload()
    assert res["per_session_bf16_kv_gb"] == 10.0
    assert res["per_session_fp8_kv_gb"] == 5.0
    assert res["ttft_speedup_x"] == 15.78
    assert res["gpu_reduction_pct"] == 62.5
    s = res["strategies"]["three_tier_apc_lmcache_mooncake_offload"]
    assert s["required_h200_gpus"] == 12
    assert s["p95_ttft_ms"] == 180
    assert s["goodput_sla_pct"] == 99.4
