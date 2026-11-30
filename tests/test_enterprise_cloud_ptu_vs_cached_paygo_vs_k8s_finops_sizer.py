from __future__ import annotations

from experiments.enterprise_cloud_ptu_vs_cached_paygo_vs_k8s_finops_sizer.run import (
    simulate_cloud_ptu_paygo_k8s_finops,
)


def test_cloud_ptu_paygo_k8s_finops_sizer() -> None:
    res = simulate_cloud_ptu_paygo_k8s_finops()
    assert res["output_ptu_weight"] == 4.0
    assert res["ptu_spillover_savings_pct"] == 62.8
    assert res["hybrid_k8s_savings_vs_paygo_pct"] == 72.0
    m = res["models"]
    assert m["hybrid_p65_ptu_plus_cached_paygo_spillover"]["monthly_cost_usd"] == 36800
    assert m["self_hosted_aks_h200_plus_cloud_burst"]["monthly_cost_usd"] == 24200
