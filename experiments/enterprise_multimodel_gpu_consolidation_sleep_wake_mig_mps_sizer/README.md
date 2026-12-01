# Experiment `#694`: Enterprise Multi-Model GPU Consolidation (`vLLM V1 / Dynamo` `0.65s` Pinned-DDR5 Sleep/Wake vs. Hardware `MIG` vs. `CUDA MPS` vs. Dedicated Silos) & Capacity Sizer

Reproducible analytical model evaluating how to consolidate an 18-model enterprise AI portfolio (`8` small specialist models `≤14B`, `4` continuous high-traffic `70B` models, and `6` bursty departmental `70B` models) onto a unified `H200` fleet.

## Run & Verify

```bash
python experiments/enterprise_multimodel_gpu_consolidation_sleep_wake_mig_mps_sizer/run.py
python -m unittest tests/test_enterprise_multimodel_gpu_consolidation_sleep_wake_mig_mps_sizer.py
```

## Key Quantitative Findings (`results.json`)

- **Sub-Second `Sleep-Wake` Physics (`0.65s` vs. `145s` K8s Scale-from-Zero)**: On `TP=2 H200` (`36.0 GB/GPU` FP8 weight shard), `Sleep Level-1` unmaps HBM pages (`36.0 GB → 0.58 GB` stub, freeing `98.4%` weight HBM) while keeping weights in Host Pinned DDR5 (`56 GB/s` per GPU PCIe Gen5 x16) and preserving compiled CUDA Graphs, waking in **`650 ms` (`223.1×` faster than `145,000 ms` K8s container cold start)**.
- **Fleet Reduction (`18` Models, `240 QPS`)**: Cuts fleet size from `64× H200` (`Scheme A` dedicated silos at `18.4%` utilization) to **`24× H200` (`4 MIG + 12 Hot + 8 Sleep-Wake`, `-62.5%` GPUs, `78.6%` utilization, `99.5%` Goodput, saving `$2,609,760` over 3 years)**.
