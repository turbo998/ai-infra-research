# Experiment `#787`: Enterprise 3-Tier Hierarchical KV Cache Pool (`HBM3e ⇄ Host DDR5 ⇄ GPUDirect Storage NVMe`) Sizer

Reproducible hit-rate, reload latency, and 3-year TCO model across `500 QPS @ 32K` (`10,000` daily workspaces = `51.2 TB` KV working set) comparing **L1 HBM-Only Cache (`38.0%` hit, `548ms` mean TTFT, `80× H200`, `$6.30M`)** against **3-Tier `1.8TB HBM3e + 12TB Pinned DDR5 + 64TB Gen5 NVMe GDS` (`94.6%` hit, `86ms` mean TTFT, `24× H200`, `$2.082M`, saving `$4.218M / -67.0%`)**.

## Run

```bash
python experiments/enterprise_tiered_kv_cache_hbm_ddr5_nvme_gds_lmcache_mooncake_sizer/run.py
```
