# Experiment `#924`: Enterprise 8-GPU `HGX` vs. Multi-Node `RDMA` vs. Rack-Scale `GB200/GB300 NVL72`, `>45kW DLC` & `IMEX` Sizer (`#539` H5)

Reproducible analytical model comparing Multi-Node `RDMA H200` (`480 μs` MoE All-to-All, `1,850 tok/s/GPU`, `128× H200`, `$9.22M`) against Rack-Scale `GB200 NVL72` (`1.8 TB/s` NVLink 5 copper spine, `34 μs` All-to-All `14.12×` faster, `8,450 tok/s/GPU` `4.57×` higher, `132 kW` DLC at `PUE 1.11`, dual `36-GPU IMEX` fault domains, `36× GB200`, `$3.62M`, saving `$5.60M / -60.7%` at `1,200 QPS @ 671B MoE`).

```bash
python experiments/enterprise_hgx_vs_multinode_rdma_vs_gb200_nvl72_dlc_imex_924/run.py
```
