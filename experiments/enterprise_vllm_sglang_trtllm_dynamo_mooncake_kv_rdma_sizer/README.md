# Experiment `#782`: Enterprise LLM Serving Engine (`vLLM v1 / SGLang / TRT-LLM`) & PD Disaggregation KV RDMA Sizer

Reproducible KV bandwidth, latency, and 3-year TCO model at `800 QPS @ 16K` comparing **Colocated Continuous Batching (`64× H200`, `640ms` TTFT, `28.4ms` ITL, `$5.04M`)**, **Uncached Stop-and-Copy PD Split (`512.0 GB/s` KV bandwidth, `48× H200`)**, and **`SGLang / vLLM v1` + `NVIDIA Dynamo (NIXL) / Mooncake` Layer-Pipelined `GPUDirect RDMA` (`17.9 GB/s` KV bandwidth, `0.4ms` exposed handoff, `24× H200` in `8P:16D`, `$1.89M`)**.

## Run

```bash
python experiments/enterprise_vllm_sglang_trtllm_dynamo_mooncake_kv_rdma_sizer/run.py
```
