from __future__ import annotations

from experiments.enterprise_wide_ep_moe_ibgda_alltoall_eplb_network_sizer.run import (
    simulate_wide_ep_moe_ibgda_and_eplb,
)


def test_wide_ep_moe_ibgda_and_eplb_sizer() -> None:
    res = simulate_wide_ep_moe_ibgda_and_eplb()
    assert res["collectives_per_step"] == 116
    assert res["exposed_comm_reduction_pct"] == 90.5
    assert res["throughput_gain_x"] == 4.09
    opt = res["configurations"]["deepep_ibgda_ep32_eplb_dual_microbatch"]
    assert opt["exposed_comm_per_token_ms"] == 1.35
    assert opt["p99_tpot_ms"] == 10.8
    assert opt["compliant_tok_per_s_per_gpu"] == 2620
