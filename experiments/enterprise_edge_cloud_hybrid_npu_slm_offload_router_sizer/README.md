# Experiment `#776`: Enterprise Edge-Cloud Hybrid AI & On-Device NPU/SLM Offload Sizer

Reproducible capacity & 3-year TCO model across `50,000` enterprise endpoints (`600 QPS` aggregate peak) comparing **100% Cloud API (`$6.48M`)**, **100% Data-Center `64× H200` (`$5.04M`)**, **100% Pure Edge SLM (`68.4%` accuracy)**, and **65% On-Device `45-TOPS` NPU (`3B/7B-INT4`) + 35% Data-Center `24× H200` Router (`95.1%` accuracy, `$1.89M` 3-yr TCO)**.

## Run

```bash
python experiments/enterprise_edge_cloud_hybrid_npu_slm_offload_router_sizer/run.py
```
