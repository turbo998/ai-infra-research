# Experiment `#912`: Enterprise Dense & MoE Parallelism (`TP/PP/DP/EP`) & Inference Acceleration Sizer (`#527` H5)

Reproducible analytical model comparing Naive Cross-Node `TP=16` (`46.5ms` TPOT, `420 tok/s/GPU`, `96× H200`, `$6.91M`) against the Golden Parallelism Matrix (`Intra-Node NVLink TP<=8`, `Attention DP × Expert EP` with `DeepEP` overlap + `Block-FP8` + `Native MTP`, achieving `11.8ms` TPOT, `1,880 tok/s/GPU`, `32× H200`, `$2.30M`, saving `$4.61M / -66.7%`).

```bash
python experiments/enterprise_dense_moe_tp_pp_dp_ep_parallelism_acceleration_912/run.py
```
