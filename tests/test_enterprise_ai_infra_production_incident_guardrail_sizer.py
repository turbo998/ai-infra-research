"""Unit tests for #675 Milestone Enterprise AI Infrastructure Production Incident & Guardrail Sizer."""

from __future__ import annotations

from experiments.enterprise_ai_infra_production_incident_guardrail_sizer.run import run_experiment


def test_enterprise_ai_infra_production_incident_guardrail_sizer() -> None:
    res = run_experiment()
    assert res["deliverable_id"] == "#675"
    assert res["milestone"] is True

    incidents = res["canonical_incidents"]
    assert len(incidents) == 6
    assert incidents[0]["unprotected_value"] == 11.4
    assert incidents[0]["protected_value"] == 99.4
    assert incidents[1]["unprotected_value"] == 640.0
    assert incidents[1]["protected_value"] == 31.5
    assert incidents[3]["unprotected_value"] == 6.2
    assert incidents[3]["protected_value"] == 43.8
    assert incidents[5]["unprotected_value"] == 870.0
    assert incidents[5]["protected_value"] == 11.2

    h = res["headline_findings"]
    assert h["recommended_posture_id"] == "posture_d_sa_6_pillar_antifragile_guardrails_recommended"
    assert h["goodput_gain_x"] == 8.72
    assert h["tpot_reduction_pct"] == 95.1
    assert h["outage_reduction_pct"] == 99.3
    assert h["fleet_availability_pct"] == 99.996
    assert h["recommended_annual_risk_cost_usd"] == 62480.0
    assert h["cost_savings_vs_naive_pct"] == 92.0
    assert h["cost_savings_vs_brute_pct"] == 95.8
