import json
from pathlib import Path

from experiments.enterprise_llm_quantization_precision_matrix_fp8_int4_nvfp4_kv_sizer.run import (
    build_quantization_precision_results,
)


def test_quantization_precision_matrix_metrics():
    repo_root = Path(__file__).resolve().parents[1]
    data = build_quantization_precision_results()

    assert data["deliverable_number"] == 687
    assert data["w4a16_vs_fp8_crossover_on_h200"][2]["decode_batch_size_b"] == 44
    assert data["w4a16_vs_fp8_crossover_on_h200"][2]["fp8_w8a8_tp1_tpot_ms"] == 27.6
    assert data["w4a16_vs_fp8_crossover_on_h200"][2]["int4_w4a16_tp1_tpot_ms"] == 27.6

    scheme_a = data["three_scheme_comparison"]["scheme_a_bf16_w16a16_kv16_h200"]
    scheme_b = data["three_scheme_comparison"]["scheme_b_fp8_w8a8_kv8_h200_recommended_hopper"]
    scheme_c = data["three_scheme_comparison"]["scheme_c_nvfp4_w4a4_kv8_b200_nextgen"]

    assert scheme_a["total_gpus"] == 84
    assert scheme_b["total_gpus"] == 40
    assert scheme_c["total_gpus"] == 18

    assert scheme_a["three_year_tco_usd"] - scheme_b["three_year_tco_usd"] == 2770944
    assert scheme_a["three_year_tco_usd"] - scheme_c["three_year_tco_usd"] == 3810384

    # Verify all deliverable files exist
    expected_files = [
        "experiments/enterprise_llm_quantization_precision_matrix_fp8_int4_nvfp4_kv_sizer/results.json",
        "assets/svg/enterprise-llm-quantization-precision-matrix-fp8-int4-nvfp4-kv-sizer-faq-summary.svg",
        "docs/components/enterprise-llm-quantization-precision-matrix-fp8-int4-nvfp4-kv-sizer-faq.md",
        "docs/components/enterprise-llm-quantization-precision-matrix-fp8-int4-nvfp4-kv-sizer-faq.en.md",
        "docs/reports/enterprise-llm-quantization-precision-matrix-fp8-int4-nvfp4-kv-sizer.html",
        "docs/reports/enterprise-llm-quantization-precision-matrix-fp8-int4-nvfp4-kv-sizer-cards.html",
        "docs/h5/llm-quantization-precision-sizer-lab.html",
    ]
    for rel_path in expected_files:
        p = repo_root / rel_path
        assert p.exists(), f"Missing deliverable: {rel_path}"

    saved = json.loads(
        (
            repo_root
            / "experiments/enterprise_llm_quantization_precision_matrix_fp8_int4_nvfp4_kv_sizer/results.json"
        ).read_text(encoding="utf-8")
    )
    assert saved["deliverable_number"] == 687

