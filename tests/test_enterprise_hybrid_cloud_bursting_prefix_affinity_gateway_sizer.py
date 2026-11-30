from experiments.enterprise_hybrid_cloud_bursting_prefix_affinity_gateway_sizer.run import (
    evaluate_hybrid_cloud_bursting_gateway,
)


def test_evaluate_hybrid_cloud_bursting_gateway() -> None:
    res = evaluate_hybrid_cloud_bursting_gateway()
    assert res["issue_id"] == 671
    archs = {a["id"]: a for a in res["architectures"]}

    opt_a = archs["A_100pct_onprem_peak_round_robin"]
    opt_b = archs["B_100pct_cloud_ptu_peak_reserved"]
    opt_c = archs["C_hybrid_reactive_429_spillover_round_robin"]
    opt_d = archs["D_3tier_prefix_affinity_proactive_littles_law"]

    assert opt_a["base_h200_gpus"] == 96
    assert opt_b["annual_tco_usd"] == 3096000
    assert opt_c["sla_pass"] is False
    assert opt_d["sla_pass"] is True
    assert opt_d["base_h200_gpus"] == 32
    assert opt_d["prefix_cache_hit_rate_pct"] == 78.5
    assert opt_d["p99_ttft_ms"] == 490.0
    assert opt_d["annual_tco_usd"] == 748200
    assert res["key_findings"]["annual_savings_vs_onprem_peak_usd"] == 841560
    assert res["key_findings"]["annual_savings_vs_onprem_peak_pct"] == 52.9
