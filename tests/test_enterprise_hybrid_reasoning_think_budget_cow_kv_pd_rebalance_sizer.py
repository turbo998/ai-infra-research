from experiments.enterprise_hybrid_reasoning_think_budget_cow_kv_pd_rebalance_sizer.run import (
    evaluate_hybrid_reasoning_architecture,
)


def test_enterprise_hybrid_reasoning_think_budget_cow_kv_pd_rebalance_sizer() -> None:
    res = evaluate_hybrid_reasoning_architecture()
    assert res["experiment_id"] == "EXP-682-HYBRID-REASONING-THINK-BUDGET-COW-KV-PD-REBALANCE-SIZER"
    naive = res["schemes"]["naive_always_think_1p2d"]
    static = res["schemes"]["static_budget_indep_bo4"]
    opt = res["schemes"]["adaptive_think_cow_kv_1p65d"]
    comp = res["comparisons"]

    assert naive["total_h200_gpus"] == 288
    assert static["total_h200_gpus"] == 176
    assert opt["total_h200_gpus"] == 60
    assert opt["prefill_gpus"] == 8
    assert opt["decode_gpus"] == 52
    assert opt["pd_ratio"] == "1P : 6.5D"
    assert comp["gpu_reduction_pct"] == 79.17
    assert comp["gpu_reduction_factor"] == 4.80
    assert comp["annual_savings_usd"] == 3794832
    assert opt["task_accuracy_pct"] > naive["task_accuracy_pct"]
    assert opt["sla_goodput_pct"] == 99.5
