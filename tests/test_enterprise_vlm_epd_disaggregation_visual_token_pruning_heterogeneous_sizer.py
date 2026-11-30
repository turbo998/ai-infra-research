import json
from pathlib import Path

from experiments.enterprise_vlm_epd_disaggregation_visual_token_pruning_heterogeneous_sizer.run import (
    build_vlm_epd_results,
)


def test_enterprise_vlm_epd_disaggregation_results_and_deliverables():
    repo_root = Path(__file__).resolve().parents[1]
    results_path = (
        repo_root
        / "experiments"
        / "enterprise_vlm_epd_disaggregation_visual_token_pruning_heterogeneous_sizer"
        / "results.json"
    )
    assert results_path.exists()
    sealed = json.loads(results_path.read_text(encoding="utf-8"))
    computed = build_vlm_epd_results()
    assert sealed == computed

    # Verify visual token compression matrix
    tiers = {t["compression_ratio"]: t for t in sealed["visual_token_compression_matrix"]}
    assert tiers["1.0x"]["visual_tokens_per_req"] == 12800
    assert tiers["1.0x"]["fp8_kv_cache_mb_per_req"] == 2187.5
    assert tiers["4.0x"]["visual_tokens_per_req"] == 3200
    assert tiers["4.0x"]["fp8_kv_cache_mb_per_req"] == 687.5
    assert tiers["4.0x"]["docvqa_chartqa_accuracy_pct"] == 94.3
    assert tiers["8.0x"]["docvqa_chartqa_accuracy_pct"] == 86.1

    # Verify 3-scheme comparison invariants
    schemes = sealed["three_scheme_comparison"]
    assert schemes["scheme_a_monolithic_colocated_vlm"]["total_h200_gpus"] == 112
    assert schemes["scheme_b_two_stage_pd_h200_only"]["total_h200_gpus"] == 64
    assert schemes["scheme_c_three_stage_heterogeneous_epd"]["l40s_encoder_gpus"] == 16
    assert schemes["scheme_c_three_stage_heterogeneous_epd"]["h200_prefill_gpus"] == 12
    assert schemes["scheme_c_three_stage_heterogeneous_epd"]["h200_decode_gpus"] == 20
    assert schemes["scheme_c_three_stage_heterogeneous_epd"]["total_h200_gpus"] == 32
    assert schemes["scheme_c_three_stage_heterogeneous_epd"]["p99_ttft_ms"] == 295.0
    assert schemes["scheme_c_three_stage_heterogeneous_epd"]["p99_tpot_ms"] == 12.8
    assert schemes["scheme_c_three_stage_heterogeneous_epd"]["annual_tco_usd"] == 848320
    assert (
        schemes["scheme_a_monolithic_colocated_vlm"]["annual_tco_usd"]
        - schemes["scheme_c_three_stage_heterogeneous_epd"]["annual_tco_usd"]
        == 1577280
    )

    # Verify all deliverable files exist
    for rel in [
        "assets/svg/enterprise-vlm-epd-disaggregation-visual-token-pruning-heterogeneous-sizer-faq-summary.svg",
        "docs/components/enterprise-vlm-epd-disaggregation-visual-token-pruning-heterogeneous-sizer-faq.md",
        "docs/components/enterprise-vlm-epd-disaggregation-visual-token-pruning-heterogeneous-sizer-faq.en.md",
        "docs/reports/enterprise-vlm-epd-disaggregation-visual-token-pruning-heterogeneous-sizer.html",
        "docs/reports/enterprise-vlm-epd-disaggregation-visual-token-pruning-heterogeneous-sizer-cards.html",
        "docs/h5/vlm-epd-disaggregation-sizer-lab.html",
    ]:
        assert (repo_root / rel).exists(), f"Missing deliverable: {rel}"
