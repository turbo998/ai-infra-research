# Enterprise Multi-Tenant LoRA Serving (`S-LoRA / Punica / vLLM Multi-LoRA`) vs. Dedicated Fine-Tuned Deployments Selection & Capacity Sizer Guide (#794)

> **Language / 语言**: [简体中文](./enterprise-multi-lora-serving-slora-punica-vs-dedicated-sft-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/multi-lora-serving-slora-punica-vs-dedicated-sft-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-multi-lora-serving-slora-punica-vs-dedicated-sft-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-multi-lora-serving-slora-punica-vs-dedicated-sft-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_multi_lora_serving_slora_punica_vs_dedicated_sft_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise 200-Tenant Multi-LoRA Serving S-LoRA/Punica vs Dedicated SFT Instances Sizer Summary](../../assets/svg/enterprise-multi-lora-serving-slora-punica-vs-dedicated-sft-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | Option A: Dedicated Fine-Tuned Model Pools (`80` Merged SFT Instances) | Option B: Shared Base + Blocking Disk Swap (`Naive Dynamic Load`) | Option C: Static HBM LoRA Slots (`38.2%` Heterogeneous-Rank Fragmentation) | Option D: **`vLLM / SGLang S-LoRA` Unified Paging + `BGMV` Batching + `Pinned DDR5` Async Prefetch** ✅ |
|---|---|---|---|---|
| **Target Enterprise Workload** | **`200` tenant/department fine-tuned adapters** on a `70B FP8` base (`r ∈ {16, 32, 64}`, mean `640 MB/adapter`, `800 QPS` total following a Zipf $\alpha=1.2$ power law) | Same (Top `15` tenants drive `75%` of traffic = `600 QPS`; `185` long-tail tenants drive `25%` = `200 QPS`) | Same (`P99 TTFT ≤ 200ms` even on cold long-tail tenants; Decode `P99 ITL ≤ 12.0ms`) | Same (single frozen `70 GB` base in HBM + unified paged pool storing both KV Cache and heterogeneous-rank LoRA pages) |
| **Base & Adapter Memory Footprint** | Replicates `70 GB` base across 80 instances = **`5,600 GB` redundant HBM** (`12.5%` avg GPU utilization) | Single `70 GB` base + `8` slots, but cold misses stall on SSD reads | Fixed max-rank ($r=64$) slot reservation wastes **`38.2%` HBM fragmentation** | **`70 GB` shared base + `48 GB` HBM Unified Paged Pool (holds Top `75` hot adapters = `96.4%` hit) + `256 GB Pinned DDR5` holding all `200` adapters (`128 GB`)** |
| **Cold Adapter Swap & Batching Overhead** | `0 ms` swap, but zero cross-tenant batch sharing | **`1,450 ms` blocking disk load** ❌ + unbatched serial adapter execution | `18.0 ms` sync PCIe copy + `+6.6ms` serial rank execution | **`2.8 ms` PCIe 5.0 layer-pipelined async prefetch (`0.3ms` exposed) + `Punica BGMV / MBGMM` fused kernel (`+1.1ms` ITL across 32 distinct adapters)** |
| **End-to-End SLA (`P99 TTFT` / `P99 ITL`)** | `128 ms` / `10.2 ms` (via massive GPU over-provisioning) | `1,580 ms` ❌ / `26.4 ms` ❌ | `295 ms` ⚠️ / `16.8 ms` ❌ | **`142 ms` ✅ / `11.4 ms` ✅ (`87.7 tok/s`)** |
| **Fleet Required for `200` Tenants @ `800 QPS`** | **`160× H200` (20 nodes)** | **`64× H200` (8 nodes · violates SLA)** | **`40× H200` (5 nodes)** | **`24× H200` (3 nodes · Cuts fleet by `-85.0%`, saving `136× H200`)** |
| **3-Year Total Cost of Ownership (TCO)** | **`$12.60M`** | **`$5.04M`** (SLA failure) | **`$3.15M`** | **`$1.89M` (Saves `$10.71M / -85.0%` over 3 years)** |

---

## 2. Core Architectural Deep Dive: Zipf Long-Tail Economics, `S-LoRA` Unified Paging & `Punica BGMV` Kernels

### Q1: Why do dedicated fine-tuned instances collapse financially when serving `200` enterprise tenants (`800 QPS`)?
Under a realistic Zipf ($\alpha=1.2$) distribution, the top `15` tenants generate `600 QPS` (`75%`), while the remaining `185` long-tail tenants average just `1.08 QPS` each. Standing up dedicated `70B FP8` (`70 GB`) instances requires **`160× H200` (`$12.60M` 3-yr TCO)** at **`12.5%` average utilization**. By freezing the shared `70 GB` base model and representing each tenant as a rank-$r=64$ LoRA adapter (`640 MB` = `0.91%` of base weight), all **`200` adapters total just `128.0 GB`**, fitting inside a single host's `256 GB Pinned DDR5` RAM.

### Q2: How do `S-LoRA` Unified Paging and `Punica BGMV / MBGMM` eliminate heterogeneous batch fragmentation and cold-swap stalls?
1. **`S-LoRA` Unified Paged Memory Pool (`0%` External Fragmentation)**: Allocates KV Cache tokens and LoRA adapter ranks ($r \in \{16, 32, 64\}$) from the same unified HBM page table (`48 GB` hot LoRA pool holding the top `75` adapters per replica = **`96.4%` hit rate** under `adapter_id` consistent-hash routing).
2. **Layer-Pipelined `Pinned DDR5` Prefetch (`2.8ms` DMA → `0.3ms` Exposed)**: On the `3.6%` long-tail miss rate, the runtime streams layer $l+1$'s LoRA weights over PCIe 5.0 (`54 GB/s`) while Tensor Cores compute layer $l$'s shared base GEMM $Y_0 = X W_0$.
3. **Fused `BGMV / MBGMM` Kernel (`+1.1ms` ITL)**: Computes $\Delta Y_i = X_i A_{\text{adapter}(i)} B_{\text{adapter}(i)}$ across `32` concurrent requests using different adapters in a single kernel launch — serving all `200` tenants and `800 QPS` on **`24× H200` (`$1.89M`, saving `$10.71M / -85.0%`)**.

---

## 3. Quantitative Decision Matrix (`200` Tenant Adapters · `800 QPS` Zipf Traffic)

| Metric | Option A: Dedicated SFT Pools | Option B: Shared Base + Disk Swap | Option C: Static LoRA Slots | Option D: **`S-LoRA` Unified Paging + `BGMV`** ✅ |
|---|---|---|---|---|
| **Total Base Weight HBM Across Fleet** | `5,600 GB` | `280 GB` | `350 GB` | **`210 GB` (12× `TP=2` replicas on `24× H200`)** |
| **HBM Hot Adapter Hit Rate** | `100%` (dedicated waste) | `52.0%` | `78.5%` (`38.2%` fragmentation) | **`96.4%` (`0%` external fragmentation)** |
| **Cold Adapter Swap Latency** | `0 ms` | `1,450 ms` ❌ (disk stall) | `18.0 ms` (sync PCIe) | **`2.8 ms` DMA (`0.3 ms` exposed ✅)** |
| **Heterogeneous Batch Decode Overhead** | Cannot batch across tenants | Cannot batch across adapters | `+6.6 ms / tok` | **`+1.1 ms / tok` ✅ (`BGMV / MBGMM`)** |
| **`P99 TTFT` / `P99 ITL`** | `128 ms` / `10.2 ms` | `1,580 ms` ❌ / `26.4 ms` ❌ | `295 ms` ⚠️ / `16.8 ms` ❌ | **`142 ms` ✅ / `11.4 ms` ✅ (`87.7 tok/s`)** |
| **Total Fleet & 3-Year TCO** | `160× H200` (`$12.60M`) | `64× H200` (`$5.04M`) | `40× H200` (`$3.15M`) | **`24× H200` (`$1.89M` · Saves `$10.71M / -85.0%`)** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Standardize All `<30 QPS` Department/Tenant Customizations on LoRA (`r=16..64`) Over Frozen FP8 Base Weights**: Never deploy dedicated full-weight `70B` instances for long-tail tenants.
- [ ] **2. Pin All `200+` Tenant Adapters in Host `Pinned DDR5` (`128 GB`) with Layer-Pipelined Async Prefetch**: Eliminate runtime disk deserialization (`1,450ms` → `2.8ms` DMA).
- [ ] **3. Configure Bounded-Load Consistent Hashing by `adapter_id` at the AI Gateway**: Route requests for the same tenant to the same `S-LoRA` replica to sustain a **`96.4%` HBM adapter hit rate**.
