# Enterprise Distributed Cross-Instance KV Cache Pool & Non-Prefix RAG Reuse Sizer (`#677`)

Reproducible analytical model for **Playbook `#677`**: comparing four enterprise KV cache management architectures for `180 QPS` multi-turn conversational + multi-document RAG workloads on `Llama-3.3-70B-Instruct (FP8)` (`L_ctx = 24,576` tokens, `1,500` active 5-minute sessions):

1. **Arch A (`stateless_hbm_only`)**: Stateless Round-Robin + Local HBM RadixCache (`14.5%` effective reuse, `P99 TTFT = 2,680 ms`, `64× H200`, `$1,065,088/yr`).
2. **Arch B (`sticky_local_hbm`)**: Envoy GIE Prefix Affinity + Local HBM Only (`42.0%` reuse due to `5.76 TB` 5-min session working set overflowing `1.36 TB` HBM KV capacity and `7.8%` strict-prefix RAG hit; `P99 TTFT = 1,340 ms`, `44× H200`, `$732,248/yr`).
3. **Arch C (`naive_tcp_redis_kv`)**: External `25GbE TCP / Redis` KV Store (`2.2 GB/s < B_crit = 3.25 GB/s` — falls into the **Negative Offload Crossover Trap** where pulling `3.84 GB` takes `1,745.5 ms` vs. `1,180 ms` GPU recompute; `52× H200`, `$898,400/yr`).
4. **Arch D (`distributed_rdma_gds_cacheblend` — Recommended)**: 3-Tier `LMCache / Mooncake Store / NVIDIA Dynamo KVBM` (`L1 HBM3e` + `L2 400G GPUDirect RDMA Pinned DDR5 @ 89.0 GB/s` + `L3 PCIe Gen5 NVMe GDS @ 28.0 GB/s`) + **`CacheBlend` Position-Independent Non-Prefix RAG Chunk Reuse** (`15%` selective cross-attention recompute), achieving **`91.4%` overall KV reuse**, **`P99 TTFT = 215 ms` (`12.47×` faster)**, **`P99 TPOT = 16.4 ms`**, and **`20× H200` (`-68.75%` GPUs, saving `$706,608/yr` or `-66.3%`)**.

## Run & Verify

```bash
python experiments/enterprise_distributed_kv_cache_pool_lmcache_mooncake_sizer/run.py
pytest tests/test_enterprise_distributed_kv_cache_pool_lmcache_mooncake_sizer.py
```
