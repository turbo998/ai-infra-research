# Enterprise 3-Tier Hierarchical KV Cache Pool (`HBM3e ⇄ Host DDR5 ⇄ GPUDirect Storage NVMe`) Selection & Capacity Sizing Guide (`LMCache` vs. `Mooncake Store` vs. `NVIDIA Dynamo KVBM`)

> **Language / 语言**: [简体中文](./enterprise-tiered-kv-cache-hbm-ddr5-nvme-gds-lmcache-mooncake-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/tiered-kv-cache-hbm-ddr5-nvme-gds-lmcache-mooncake-lab.html) · [🧮 HTML Interactive Sizer](../reports/enterprise-tiered-kv-cache-hbm-ddr5-nvme-gds-lmcache-mooncake-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-tiered-kv-cache-hbm-ddr5-nvme-gds-lmcache-mooncake-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_tiered_kv_cache_hbm_ddr5_nvme_gds_lmcache_mooncake_sizer/README.md)

![Enterprise 3-Tier Hierarchical KV Cache Pool Summary](../../assets/svg/enterprise-tiered-kv-cache-hbm-ddr5-nvme-gds-lmcache-mooncake-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Read)

| Dimension | Option A: L1 HBM3e-Only Cache (`1.8 TB` Usable; Evicts Workspaces After `<3` Minutes) | Option B: 2-Tier `L1 HBM3e (1.8TB)` + `L2 Host Pinned DDR5 (12TB)` | Option C (Recommended): **3-Tier Hierarchical KV Pool (`1.8TB HBM3e` + `12TB Pinned DDR5` + `64TB Gen5 NVMe RAID-0 via GPUDirect Storage GDS`)** |
| :--- | :--- | :--- | :--- |
| **Target Scenario** | Stateless single-turn short queries | Short `<15-minute` multi-turn sessions | **Enterprise coding repos, legal/financial document workspaces, and all-day multi-turn agents (`500 QPS` · `32K` context · `10,000` active daily workspaces = `51.2 TB` KV working set)** |
| **All-Day Workspace KV Hit Rate** | **`38.0%`** (`1.8 TB` HBM holds only `3.5%` of the `51.2 TB` daily working set) | `72.2%` (`38.0%` L1 + `34.2%` L2) | **`94.6%` (`38.0%` L1 HBM + `34.2%` L2 DDR5 + `22.4%` L3 NVMe GDS — zero workspace eviction across an 8-hour workday!)** |
| **`32K` Context Acquisition Latency** | Full `32K` prefill recompute takes **`820 ms`** (`548 ms` weighted mean `TTFT`) | `18 ms` from L2 DDR5 (`252 ms` weighted `TTFT`) | **`42 ms` from L3 NVMe via `cuFile GDS` (`19.5×` faster than `820ms` recompute! Weighted mean `TTFT = 86 ms`, `6.37×` faster)** |
| **Storage Tier Media Cost (`$ / GB`)** | **`$220.00 / GB`** (`HBM3e`) | `$4.00 / GB` (`DDR5 RDIMM`) | **`$0.08 / GB` (`PCIe Gen5 NVMe SSD` — `2,750×` cheaper per GB than HBM3e!)** |
| **Fleet for `500 QPS @ 32K` & 3-Yr TCO** | **`80× H200`** (56 GPUs wasted recomputing evicted prefixes!) · **`$6.30M` 3-Yr TCO** | `40× H200` + `12TB DDR5` · **`$3.29M` 3-Yr TCO** | **`24× H200` (`-70.0%` GPUs — 56 fewer H200s!) + `12TB DDR5 + 64TB NVMe` · `$2.08M` 3-Yr TCO (`$4.22M / -67.0%` saved)** |

> **Architect's Takeaway**: Across `10,000` active engineers or analysts working on `32K`-token repositories and document folders (`~5.12 GB` KV per workspace), the active daily KV working set reaches **`51.2 TB`**—yet `24× H200` GPUs provide only **`1.8 TB` of usable `HBM3e`** (`3.5%` of the working set). Relying on HBM alone causes constant LRU eviction (`38.0%` hit rate), burning **`56× extra H200 GPUs` (`$4.41M`)** just to recompute evicted `32K` prompts (`820ms` per miss). By deploying a **3-Tier Hierarchical KV Pool (`LMCache` / `Mooncake Store` / `NVIDIA Dynamo KVBM`)** combining **`1.8 TB` L1 HBM3e (`$220/GB`) + `12 TB` L2 Pinned DDR5 (`$4/GB`, `18ms` reload) + `64 TB` L3 Gen5 NVMe RAID-0 via `GPUDirect Storage (cuFile)` (`$0.08/GB`, `28 GB/s/node`, `42ms` zero-copy DMA reload — `19.5×` faster than `820ms` recompute)**, enterprises lift all-day KV cache hit rate to **`94.6%`**, cut mean `TTFT` **`6.37×` (`548 → 86ms`)**, shrink the GPU fleet by **`-70.0%` (`80 → 24× H200`)**, and save **`$4.22M (-67.0%)` over 3 years**.

---

## 2. Quantitative Tiered Reload vs. Recompute Math & Checklist

1. **Reload Latency vs. `820ms` Full `32K` Prefill Recompute**:
   - **L2 Pinned DDR5 (`56 GB/s` PCIe Gen5 x16)**: $1.0\text{ GB} / 56\text{ GB/s} \approx \mathbf{18.0\text{ ms}}$ (`45.5×` faster than recompute).
   - **L3 Gen5 NVMe RAID-0 (`28 GB/s` `cuFile` GDS)**: $1.18\text{ GB} / 28\text{ GB/s} \approx \mathbf{42.0\text{ ms}}$ (`19.5×` faster than recompute).
2. **Pre-Production Checklist**:
   - [ ] Enable `GPUDirect Storage (nvidia-fs / cuFile)` with `O_DIRECT` on an 8-drive PCIe Gen5 NVMe RAID-0 array per node (`≥28 GB/s` direct-to-HBM DMA without CPU bounce buffers).
   - [ ] Configure asynchronous background demotion from L1 HBM (`>75%` watermark) to L2 DDR5 and L3 NVMe rather than synchronous eviction on the critical path.
