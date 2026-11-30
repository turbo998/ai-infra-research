# `#673` — Enterprise Agentic RL Rollout & Online Post-Training Disaggregated Infrastructure Sizer

Reproducible analytical model comparing **4 post-training RL infrastructure architectures** (`Sync Colocated Naive`, `Colocated HybridEngine IPC`, `Unbounded Async Disaggregated`, and `Staleness-Bounded Disaggregated Rollout+Trainer + Partial-Trajectory Prefix Continuation + Async Verifier Pool`) for a `1,000`-step `GRPO` (`G=8`) campaign on `64× H200` (`16.0M` tokens/step, `P99 L_out = 24,576`).

## Run & Verify

```bash
python experiments/enterprise_agentic_rl_disaggregated_rollout_post_training_sizer/run.py
python -m pytest tests/test_enterprise_agentic_rl_disaggregated_rollout_post_training_sizer.py -q
```
