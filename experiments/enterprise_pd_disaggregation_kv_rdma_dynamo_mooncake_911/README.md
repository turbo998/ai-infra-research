# Experiment `#911`: Enterprise PD Disaggregation vs. Colocated Chunked Prefill & KV RDMA Bandwidth Sizer (`#526` H5)

Reproducible analytical model comparing Colocated Continuous Batching (`80× H200`, `$5.76M`, `132.0ms` P99 ITL), Colocated Chunked Prefill (`56× H200`, `$4.03M`, `38.5ms` P99 ITL), and Disaggregated Prefill-Decode (`12P + 20D = 32× GPUs`, `$2.30M`, `11.8ms` P99 ITL, saving `$3.46M / -60.0%`) at `400 QPS @ 16K in / 512 out`.

```bash
python experiments/enterprise_pd_disaggregation_kv_rdma_dynamo_mooncake_911/run.py
```
