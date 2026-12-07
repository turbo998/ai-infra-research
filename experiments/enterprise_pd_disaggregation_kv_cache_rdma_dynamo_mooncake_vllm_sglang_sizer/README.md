# Experiment #837: Enterprise PD Disaggregation, KV Cache RDMA Bandwidth & Dynamo/Mooncake/vLLM/SGLang Sizer

Reproduces the quantitative metrics for Guide `#837` (`enterprise-pd-disaggregation-kv-cache-rdma-dynamo-mooncake-vllm-sglang-sizer-faq.md`):
- **PD Disaggregation (`12P + 4Flex + 16D = 32× H200`) vs. Colocated Continuous Batching (`88× H200`) at `600 QPS @ 16K`**: Eliminates compute-bound Prefill interference on memory-bandwidth-bound Decode, cutting `P99 ITL` from `64.5ms` to **`12.4ms` (`5.20×` faster)** and lifting SLA Goodput from `31.4%` to **`99.5%` (`3.17×`)**.
- **KV Cache RDMA Bandwidth Compression & Layer-Pipelined NIXL/Mooncake Transfer**: Combines `84.0%` global Radix Prefix Cache hit rate + `MLA FP8` (`1,500 GB/s → 55.3 GB/s`, `-96.3%`) with layer-wise pipelined `GPUDirect RDMA` (`0.45ms` exposed handoff vs. `285ms` stop-and-copy), shrinking fleet from `88× H200` (`$6.34M`) to **`32× H200` (`$2.30M`, saving `$4.03M / -63.6%`)**.
