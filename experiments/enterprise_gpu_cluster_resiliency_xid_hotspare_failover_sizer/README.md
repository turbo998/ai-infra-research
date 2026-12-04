# Experiment `#774`: Enterprise GPU Cluster Resiliency, XID Fault Isolation & `N+1` Warm Standby Sizer

Reproducible resiliency, Markov availability, and 3-year redundancy TCO model for a **`256× H200` production cluster** comparing **Passive Recovery (`42.0 min` MTTR, `99.12%` SLA)**, **`1+1` Full Duplication (`+256× H200` = `+$20.16M`)**, and **`200ms` DCGM Isolation + `Token-Offset` SSE Stream Resume + `N+2` Warm Standby Nodes (`+16× H200` = `6.25%` overhead, `3.2s` MTTR, `99.992%` SLA, `$1.26M`)**.

## Run

```bash
python experiments/enterprise_gpu_cluster_resiliency_xid_hotspare_failover_sizer/run.py
```
