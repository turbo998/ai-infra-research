from __future__ import annotations

from experiments.enterprise_llm_inference_compounding_acceleration_stack_engine_sizer.run import (
    compute_compounding_vs_interference,
    compute_tpm_ptu_conversion,
    run_experiment,
)


def test_tpm_and_cloud_ptu_conversion() -> None:
    conv = compute_tpm_ptu_conversion(qps=300.0, input_tokens=16384, output_tokens=1024)
    assert conv["input_tpm_millions"] == 294.91
    assert conv["output_tpm_millions"] == 18.43
    assert conv["total_unweighted_tpm_millions"] == 313.34
    assert conv["weighted_ptu_tpm_millions"] == 368.64
    assert conv["required_cloud_ptus"] == 980
    assert conv["annual_ptu_cost_usd"] == 2940000.0


def test_compounding_vs_interference_matrix() -> None:
    comp = compute_compounding_vs_interference()
    assert comp["naive_linear_product_x"] == 22.79
    assert comp["golden_fleet_reduction_x"] == 3.64
    assert comp["golden_goodput_per_gpu_multiplier_x"] == 7.51
    modes = [item["mode"] for item in comp["pairwise_interactions"]]
    assert modes.count("Constructive Synergy") == 3
    assert modes.count("Destructive Interference") == 3


def test_full_experiment_architectures_and_savings() -> None:
    res = run_experiment()
    arch_a = res["architectures"]["arch_a_cloud_managed_ptu_baseline"]
    arch_b = res["architectures"]["arch_b_naive_colocated_vllm_baseline"]
    arch_c = res["architectures"]["arch_c_overstacked_interference_antipattern"]
    arch_d = res["architectures"]["arch_d_golden_roofline_compounding_stack"]

    assert arch_b["gpu_count"] == 160
    assert arch_c["gpu_count"] == 96
    assert arch_c["p99_tpot_ms"] > arch_b["p99_tpot_ms"]  # 27.6 ms > 24.8 ms due to interference
    assert arch_d["gpu_count"] == 44
    assert arch_d["prefill_gpus"] == 12
    assert arch_d["decode_gpus"] == 32
    assert arch_d["p99_ttft_ms"] == 285.0
    assert arch_d["p99_tpot_ms"] == 13.8
    assert arch_d["sla_goodput_pct"] == 99.6
    assert res["key_findings"]["gpu_saved_vs_arch_b"] == 116
    assert res["key_findings"]["gpu_reduction_pct_vs_arch_b"] == 72.5
    assert res["key_findings"]["annual_savings_vs_cloud_ptu_usd"] == round(
        arch_a["annual_tco_usd"] - arch_d["annual_tco_usd"], 2
    )
