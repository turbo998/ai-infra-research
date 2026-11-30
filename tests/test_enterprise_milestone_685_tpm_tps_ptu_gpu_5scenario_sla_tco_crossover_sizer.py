import json
from pathlib import Path

from experiments.enterprise_milestone_685_tpm_tps_ptu_gpu_5scenario_sla_tco_crossover_sizer.run import (
    build_results as build_milestone_685_results,
)


def test_enterprise_milestone_685_results_and_deliverables():
    repo_root = Path(__file__).resolve().parents[1]
    results_path = (
        repo_root
        / "experiments"
        / "enterprise_milestone_685_tpm_tps_ptu_gpu_5scenario_sla_tco_crossover_sizer"
        / "results.json"
    )
    assert results_path.exists()
    sealed = json.loads(results_path.read_text(encoding="utf-8"))
    computed = build_milestone_685_results()
    assert sealed == computed

    # Verify portfolio & Little's Law invariants
    rollup = sealed["portfolio_rollup"]
    assert rollup["daytime_online_peak_qps"] == 370.0
    assert rollup["daytime_weighted_wcu_tpm_millions"] == 233.46
    assert rollup["daytime_pure_cloud_ptus_needed"] == 779
    assert rollup["daytime_little_law_active_streams"] == 2235.6
    assert rollup["nightly_batch_completion_hours_on_40_harvested_gpus"] == 6.4

    # Verify S4 (<think> reasoning) holds >1,190 concurrent streams despite only 25 QPS
    s4 = [s for s in sealed["five_enterprise_scenarios"] if s["id"] == "S4_hybrid_deep_reasoning"][0]
    assert s4["peak_qps"] == 25.0
    assert s4["little_law_concurrent_streams"] == 1198.8
    assert s4["kv_cache_hbm_gb_fp8"] == 1899.35

    # Verify 3-scheme fleet and TCO numbers
    schemes = sealed["three_scheme_comparison"]
    assert schemes["scheme_a_siloed_per_bu_colocated"]["total_h200_gpus"] == 128
    assert schemes["scheme_b_shared_monolithic_colocated"]["total_h200_gpus"] == 80
    assert schemes["scheme_c_685_unified_disaggregated_platform"]["total_h200_gpus"] == 48
    assert schemes["scheme_c_685_unified_disaggregated_platform"]["annual_tco_usd"] == 1082400
    assert schemes["scheme_c_685_unified_disaggregated_platform"]["three_year_tco_usd"] == 3247200
    assert (
        schemes["scheme_a_siloed_per_bu_colocated"]["three_year_tco_usd"]
        - schemes["scheme_c_685_unified_disaggregated_platform"]["three_year_tco_usd"]
        == 4813728
    )

    # Verify all deliverable files exist
    for rel in [
        "assets/svg/enterprise-milestone-685-tpm-tps-ptu-gpu-5scenario-sla-tco-crossover-faq-summary.svg",
        "docs/components/enterprise-milestone-685-tpm-tps-ptu-gpu-5scenario-sla-tco-crossover-sizer-faq.md",
        "docs/components/enterprise-milestone-685-tpm-tps-ptu-gpu-5scenario-sla-tco-crossover-sizer-faq.en.md",
        "docs/reports/enterprise-milestone-685-tpm-tps-ptu-gpu-5scenario-sla-tco-crossover-sizer.html",
        "docs/reports/enterprise-milestone-685-tpm-tps-ptu-gpu-5scenario-sla-tco-crossover-sizer-cards.html",
        "docs/h5/milestone-685-tpm-tps-ptu-gpu-5scenario-sla-tco-crossover-lab.html",
    ]:
        assert (repo_root / rel).exists(), f"Missing deliverable: {rel}"
