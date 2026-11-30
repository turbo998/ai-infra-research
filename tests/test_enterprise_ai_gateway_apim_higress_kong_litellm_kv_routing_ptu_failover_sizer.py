from __future__ import annotations

import json
from pathlib import Path

from experiments.enterprise_ai_gateway_apim_higress_kong_litellm_kv_routing_ptu_failover_sizer.run import (
    build_results,
)


def test_enterprise_ai_gateway_apim_higress_kong_litellm_kv_routing_ptu_failover_sizer() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    results_path = (
        repo_root
        / "experiments"
        / "enterprise_ai_gateway_apim_higress_kong_litellm_kv_routing_ptu_failover_sizer"
        / "results.json"
    )
    assert results_path.exists(), "results.json must exist"
    on_disk = json.loads(results_path.read_text(encoding="utf-8"))
    computed = build_results()
    assert on_disk == computed

    wb = computed["workload_baseline"]
    assert wb["qps_peak"] == 500.0
    assert wb["concurrent_sse_streams_peak"] == 6000
    assert wb["weighted_tpm_peak_m"] == 245.76
    assert wb["pure_cloud_ptus_needed"] == 820
    assert wb["pure_cloud_ptu_annual_usd"] == 2460000

    schemes = computed["schemes"]
    sa = schemes["scheme_a_naive_l7_nginx_round_robin"]
    sb = schemes["scheme_b_python_proxy_naive_semcache"]
    sc = schemes["scheme_c_dual_tier_apim_higress_kv_guarded"]

    assert sa["total_h200_gpus"] == 80
    assert sb["total_h200_gpus"] == 48
    assert sc["total_h200_gpus"] == 32
    assert sc["p99_ttft_ms"] == 195.0
    assert sc["p99_tpot_ms"] == 13.4
    assert sc["sla_goodput_pct"] == 99.7
    assert sc["prefix_kv_hit_rate_pct"] == 89.4
    assert sc["false_positive_contamination_pct"] == 0.02

    summary = computed["summary"]
    assert summary["ttft_speedup_c_vs_a"] == 17.85
    assert summary["gpu_reduction_pct_c_vs_a"] == 60.0
    assert summary["annual_savings_c_vs_a_usd"] == 884882

    required_files = [
        repo_root / "assets" / "svg" / "enterprise-ai-gateway-apim-higress-kong-litellm-kv-routing-ptu-failover-faq-summary.svg",
        repo_root / "docs" / "components" / "enterprise-ai-gateway-apim-higress-kong-litellm-kv-routing-ptu-failover-sizer-faq.md",
        repo_root / "docs" / "components" / "enterprise-ai-gateway-apim-higress-kong-litellm-kv-routing-ptu-failover-sizer-faq.en.md",
        repo_root / "docs" / "reports" / "enterprise-ai-gateway-apim-higress-kong-litellm-kv-routing-ptu-failover-sizer.html",
        repo_root / "docs" / "reports" / "enterprise-ai-gateway-apim-higress-kong-litellm-kv-routing-ptu-failover-sizer-cards.html",
        repo_root / "docs" / "h5" / "ai-gateway-apim-higress-kong-litellm-kv-routing-sizer-lab.html",
    ]
    for path in required_files:
        assert path.exists(), f"Missing required deliverable: {path}"
