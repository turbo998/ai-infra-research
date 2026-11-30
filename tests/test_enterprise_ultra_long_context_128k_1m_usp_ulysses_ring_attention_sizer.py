from experiments.enterprise_ultra_long_context_128k_1m_usp_ulysses_ring_attention_sizer.run import (
    evaluate_ultra_long_context_parallelism,
)


def test_ultra_long_context_usp_sizer() -> None:
    res = evaluate_ultra_long_context_parallelism()
    assert res["deliverable_id"] == "#669"
    summary = res["summary"]
    assert summary["ttft_256k_speedup_x"] == 15.35
    assert summary["ttft_1m_speedup_x"] == 15.95
    assert summary["decode_p99_tpot_reduction_x"] == 45.07
    assert summary["naive_ring_causal_waste_pct"] == 43.8
    assert summary["zigzag_ring_balance_pct"] == 98.5
    assert summary["gpu_reduction_pct"] == 37.5
    assert summary["annual_savings_usd"] == 662400
