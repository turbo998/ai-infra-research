# Experiment #682 — Enterprise Hybrid Reasoning (`<think>` vs. `/no_think`) Dual-Mode Routing, Entropy Early-Stop `<EOS_THINK>`, Copy-on-Write (`CoW`) `Best-of-N` KV Forking & `1P:6.5D` Decode-Heavy PD Sizer

Reproducible analytical capacity model for **Topic #682**:
- Evaluates a `120 QPS` enterprise hybrid reasoning workload (`55%` Tier-1 Routine, `30%` Tier-2 Analytical, `15%` Tier-3 Hard Verification; `4,096` input tokens, `512` visible answer tokens).
- Compares **Naive Always-On Uncapped `<think>` (`1P:2D`, `288× H200`, `$4.79M/yr`)** and **Static Budget + Independent `Best-of-4` (`176× H200`, `$2.93M/yr`)** against **Dual-Mode Routing + Entropy `<EOS_THINK>` + CoW PagedKV Forking + `1P:6.5D` Asymmetric PD with MTP (`60× H200` = `8P + 52D`, `$998.6K/yr`, `-79.17%` GPUs)**.

## Run

```bash
python experiments/enterprise_hybrid_reasoning_think_budget_cow_kv_pd_rebalance_sizer/run.py
pytest tests/test_enterprise_hybrid_reasoning_think_budget_cow_kv_pd_rebalance_sizer.py -q
```
