"""Unit tests for #679 Enterprise 671B Sparse MoE Wide-EP, DeepEP, EPLB & NVL72 vs H200 Sizer."""

from experiments.enterprise_moe_wide_ep_deepep_eplb_nvlink72_vs_h200_sizer.run import (
    build_results,
    compute_a2a_volume_kib_per_token_per_layer,
    compute_moe_expert_touch_fraction,
)


def test_moe_expert_touch_probability_amplification() -> None:
    # At B=1 token, 8/256 = 3.125% of experts touched
    f_b1 = compute_moe_expert_touch_fraction(256, 8, 1)
    assert abs(f_b1 - 0.0312) < 1e-3

    # At B=64 tokens, >86% of all 256 routed experts are touched at least once
    f_b64 = compute_moe_expert_touch_fraction(256, 8, 64)
    assert f_b64 > 0.86


def test_a2a_communication_volume_math() -> None:
    # EP=32: 8 * 7168 * (1 + 2) * (31/32) / 1024 = 162.75 KiB/tok/layer (9.22 MiB across 58 layers)
    kib_ep32 = compute_a2a_volume_kib_per_token_per_layer(7168, 8, 32, 1, 2)
    assert abs(kib_ep32 - 162.75) < 0.05


def test_architectures_and_sla_compliance() -> None:
    res = build_results()
    assert res["topic_id"] == 679
    archs = {a["id"]: a for a in res["architectures"]}

    arch_a = archs["arch_a_naive_cross_node_tp16"]
    arch_b = archs["arch_b_wide_ep32_blocking_nccl_no_eplb"]
    arch_c = archs["arch_c_pd_deepep_eplb_h200"]
    arch_d = archs["arch_d_gb200_nvl72_wide_ep64"]

    # Naive TP=16 and Blocking No-EPLB violate 25ms P99 TPOT SLA
    assert arch_a["p99_tpot_ms"] > 25.0
    assert arch_b["p99_tpot_ms"] > 25.0

    # Arch C (PD H200 + DeepEP + EPLB) and Arch D (GB200 NVL72) meet 800ms TTFT & 25ms TPOT
    assert arch_c["p99_ttft_ms"] <= 800.0
    assert arch_c["p99_tpot_ms"] <= 25.0
    assert arch_c["total_gpus"] == 48
    assert res["summary"]["h200_gpu_reduction_vs_naive_tp16_pct"] == 62.5

    assert arch_d["p99_tpot_ms"] < 10.0
    assert arch_d["total_gpus"] == 24
