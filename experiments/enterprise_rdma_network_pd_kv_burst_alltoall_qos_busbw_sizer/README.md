# Experiment `#683`: Enterprise `400G/800G` RDMA Network Architecture (`InfiniBand NDR` vs. `RoCEv2 Spectrum-X / UEC`), `algbw → busbw` Math, Dual-DSCP QoS Isolation & Layer-Wise KV Transfer Sizer

Reproducible capacity, latency, and queue-depth analytical model for **Playbook `#683`**:
- Exact `algbw → busbw` conversion multipliers across `NVLS / SHARP Tree AllReduce`, `Ring AllReduce`, `Sequence Parallel AllGather / ReduceScatter`, `MoE Wide-EP All-to-All`, and `PD Disaggregation KV RDMA Write`;
- Quantitative comparison of **Scheme A (`2:1` Oversubscribed RoCEv2 + Static ECMP + Shared Queue)**, **Scheme B (`1:1` Rail-Optimized `400G InfiniBand NDR` + Stop-and-Copy KV)**, and **Scheme C (`1:1` Rail-Optimized `400G AI RoCEv2` with Flowlet/Packet-Spraying DLB + Dual-DSCP `TC6/TC3` QoS Isolation + Layer-Wise Pipelined GPUDirect RDMA KV Transfer)**.

## Run

```bash
python experiments/enterprise_rdma_network_pd_kv_burst_alltoall_qos_busbw_sizer/run.py
pytest tests/test_enterprise_rdma_network_pd_kv_burst_alltoall_qos_busbw_sizer.py -q
```
