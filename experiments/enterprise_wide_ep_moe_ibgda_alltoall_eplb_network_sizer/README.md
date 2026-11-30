# Enterprise Wide-EP MoE (`DeepSeek-V3/R1 671B` & `Qwen3-235B`) `All-to-All` Microsecond Latency Budget, `DeepEP IBGDA` Zero-CPU-Proxy RDMA & `EPLB` Hot-Expert Replication Sizer (`#670`)

Reproducible analytical model quantifying why `671B MoE` Decode executes `116` `All-to-All` collectives (`58` Dispatch + `58` Combine) per token, why CPU-proxied RDMA (`35 µs` doorbell) and power-law hot experts (`3.80×` load skew) degrade effective `busbw` to `26.3%` (`14.20 ms` exposed communication, `P99 TPOT = 28.5 ms`), and how **`DeepEP IBGDA` (`4.2 µs` GPU-initiated RDMA) + Hierarchical NVLink-to-RDMA forwarding + `EPLB` Hot-Expert Replication (`1.14×` skew) + Two-Microbatch Overlap** cuts exposed communication by `90.5%` (`1.35 ms/tok`), improves `P99 TPOT` to **`10.8 ms` (`2.64×` faster)**, and increases compliant throughput by **`4.09×` (`640 → 2,620 tok/s/GPU`, `$0.045/1M`)**.

```bash
python experiments/enterprise_wide_ep_moe_ibgda_alltoall_eplb_network_sizer/run.py
pytest tests/test_enterprise_wide_ep_moe_ibgda_alltoall_eplb_network_sizer.py -q
```
