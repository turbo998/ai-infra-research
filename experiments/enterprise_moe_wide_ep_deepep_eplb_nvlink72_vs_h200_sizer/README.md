# Experiment #679 — Enterprise 671B Sparse MoE Production Serving Architecture: Wide Expert Parallelism (`Attention DP + EP=32/64 + DeepEP`), `EPLB` Load Balancing & `GB200 NVL72` vs. `H200 400G RDMA` Sizer

Reproducible analytical model evaluating why `671B` Sparse MoE (`256` routed experts, `K=8` active) collapses under naive cross-node `TP=16` (`86.5%` expert touch probability reading `36.28 GB/GPU/step` at `<4.2%` Tensor Core MFU), and how `PD-Disaggregated Attention DP + Wide EP=16/32 + DeepEP HT/LL + EPLB (288-Slot)` on `H200 400G RDMA` or `Wide EP=64` on `GB200 NVL72` restores `99.5%–99.9%` SLA goodput while cutting GPU count by `62.5%–81.25%`.

## Run
```bash
python experiments/enterprise_moe_wide_ep_deepep_eplb_nvlink72_vs_h200_sizer/run.py
pytest tests/test_enterprise_moe_wide_ep_deepep_eplb_nvlink72_vs_h200_sizer.py
```
