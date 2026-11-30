from __future__ import annotations

from experiments.enterprise_multi_lora_adapter_serving_pool_sizer.run import (
    build_summary,
    compute_adapter_footprint,
)


def test_multi_lora_adapter_footprint_and_architectures() -> None:
    fp = compute_adapter_footprint(rank=64, tp_degree=2)
    assert 820.0 <= fp["total_params_millions"] <= 840.0
    assert 0.80 <= fp["fp8_gb"] <= 0.85
    assert 0.40 <= fp["per_gpu_tp2_fp8_gb"] <= 0.43

    summary = build_summary()
    assert summary["playbook_number"] == 676
    archs = {a["arch_id"]: a for a in summary["architectures"]}

    # Arch-D serves all 500 tenants on 16x H200 with 96.8% L1 hit rate and <300ms TTFT
    assert archs["Arch-D"]["tenants_supported"] == 500
    assert archs["Arch-D"]["total_gpus"] == 16
    assert archs["Arch-D"]["hbm_l1_hit_rate_pct"] >= 95.0
    assert archs["Arch-D"]["p99_ttft_ms"] <= 300.0
    assert archs["Arch-D"]["p99_tpot_ms"] <= 26.0
    assert archs["Arch-D"]["goodput_pct"] >= 99.0

    # Savings vs Top-64 dedicated (128 GPUs -> 16 GPUs = 87.5% reduction)
    kf = summary["key_findings"]
    assert kf["gpu_reduction_vs_top64_dedicated_pct"] == 87.5
    assert kf["annual_savings_vs_top64_dedicated_usd"] > 1_800_000
    assert kf["single_tenant_merge_promotion_qps"] == 18.5
