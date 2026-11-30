from __future__ import annotations

from experiments.enterprise_milestone_670_sa_12formula_sizing_atlas.run import build_results


def test_milestone_670_sa_12formula_sizing_atlas() -> None:
    res = build_results()
    assert res["milestone_number"] == 670
    assert len(res["twelve_golden_formulas"]) == 12

    hf = res["headline_findings"]
    assert hf["naive_gpus"] == 112
    assert hf["optimized_gpus"] == 32
    assert hf["gpu_reduction_pct"] == 71.4
    assert hf["ttft_speedup_x"] == 12.54
    assert hf["tpot_speedup_x"] == 4.69
    assert hf["tco_reduction_x"] == 4.62
    assert hf["three_year_savings_usd"] == 7020000
