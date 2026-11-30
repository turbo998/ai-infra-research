from __future__ import annotations

import json
from pathlib import Path

from experiments.enterprise_speculative_decoding_eagle3_mtp_roofline_sizer.run import (
    evaluate_speculative_decoding_architectures,
    expected_accepted_tokens,
)


def test_expected_accepted_tokens_formula() -> None:
    assert round(expected_accepted_tokens(0.81, 4), 2) == 3.43
    assert round(expected_accepted_tokens(0.695, 5), 2) == 2.91
    assert round(expected_accepted_tokens(0.54, 4), 2) == 2.07
    assert expected_accepted_tokens(0.80, 0) == 1.0


def test_speculative_decoding_roofline_and_fleet_metrics() -> None:
    data = evaluate_speculative_decoding_architectures()
    assert data["report_id"] == "#678"
    w = data["workload"]
    assert w["tp2_weight_shard_gb"] == 35.3
    assert w["tp2_weight_read_ms"] == 9.44
    assert w["tp2_standard_step_b32_ms"] == 18.2
    assert w["ridge_point_tokens"] == 307.5
    assert w["b_crossover_tps_eagle3_g4"] == 36
    assert w["b_crossover_tps_draft8b_g5"] == 18

    archs = data["architectures"]
    a = archs["arch_a_autoregressive_tp8_overprovisioned"]
    b = archs["arch_b_standalone_8b_draft_static_gamma5"]
    c = archs["arch_c_prompt_lookup_ngram_gamma4"]
    d = archs["arch_d_eagle3_mtp_adaptive_pd_tp2"]

    assert a["total_h200_gpus"] == 128
    assert a["p99_tpot_ms"] == 9.4
    assert b["total_h200_gpus"] == 64
    assert b["p99_tpot_ms"] == 15.8
    assert c["total_h200_gpus"] == 48
    assert c["p99_tpot_ms"] == 10.8
    assert d["total_h200_gpus"] == 36
    assert d["p99_tpot_ms"] == 6.8
    assert d["per_user_tokens_per_sec"] == 147.1
    assert d["sla_goodput_pct"] == 99.6

    kf = data["key_findings"]
    assert kf["tpot_speedup_vs_std_tp2_x"] == 2.68
    assert kf["gpu_reduction_vs_tp8_pct"] == 71.88
    assert kf["annual_savings_vs_tp8_usd"] == 1531064


def test_results_json_matches_evaluation() -> None:
    results_path = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "enterprise_speculative_decoding_eagle3_mtp_roofline_sizer"
        / "results.json"
    )
    if results_path.exists():
        on_disk = json.loads(results_path.read_text(encoding="utf-8"))
        assert on_disk == evaluate_speculative_decoding_architectures()
