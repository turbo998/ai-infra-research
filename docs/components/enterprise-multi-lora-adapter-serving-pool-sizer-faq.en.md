# Enterprise 500-Tenant Multi-LoRA Serving (`S-LoRA` / `Punica` / `vLLM`) vs. Dedicated Merged Pods Architecture, 3-Tier Paged Adapter Pool & PCIe Hot-Swap Bandwidth Sizer

> **Language / 语言**: [简体中文](./enterprise-multi-lora-adapter-serving-pool-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/multi-lora-adapter-serving-pool-sizer-lab.html) · [🧮 HTML Sizer](../reports/enterprise-multi-lora-adapter-serving-pool-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-multi-lora-adapter-serving-pool-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_multi_lora_adapter_serving_pool_sizer/README.md) · [Back to Catalog](../full-catalog-en.md)

![Enterprise 500-Tenant Multi-LoRA Serving & 3-Tier Adapter Pool Architecture Summary](../../assets/svg/enterprise-multi-lora-adapter-serving-pool-faq-summary.svg)

---

## 1. 3-Minute Executive Summary

> **Core Architectural Verdict (The Golden Rule of Multi-LoRA Serving)**:
> When serving **`500` enterprise tenant or domain-specific LoRA adapters** (`rank r=64` across all `7` linear projections `q/k/v/o/gate/up/down` on `Llama-3.3-70B-FP8`, `240 QPS` aggregate traffic, `L_in=2,048`, `L_out=384`, Zipf popularity $\alpha=1.15$):
> 1. **Never deploy Dedicated Merged-Weight Pods ($W' = W_0 + BA$) for medium or long-tail tenants**: Even provisioning 1 `TP=2` pod for just the **Top-64 tenants** consumes **`128× H200 GPUs` (`$2.13M/yr`)** at a dismal **`11.8%` average GPU utilization**, while completely dropping the remaining `436` tenants (serving all `500` dedicatedly would require **`1,000× H200` / `$16.64M/yr`**).
> 2. **Never run Multi-LoRA with Uncached Disk Swapping or Stateless Round-Robin Routing**: Loading a `1.66 GB` (`BF16`) / `0.83 GB` (`FP8`) adapter on demand from SSD/NFS (`2.5 GB/s`) injects a **`662 ms` I/O stall**, spiking `P99 TTFT` to **`1,840 ms`**. Meanwhile, stateless `Round-Robin` forces every replica to see all `500` tenants, depressing HBM L1 hit rates to **`68.2%`** and mixing **`14.2` distinct adapters per batch**, which inflates `Punica/S-LoRA` Segmented-BGMV TPOT overhead by **`+66.1%` (`38.2 ms`)**.
> 3. **Recommended SA Reference Architecture (`Bounded-Load Tenant+Prefix Affinity Gateway + 3-Tier Paged S-LoRA Pool`)**: Serves all **`500` tenants** at `240 QPS` on just **`16× H200` (`8× TP=2` replicas, `$266,304/yr`)** — using `c=1.25` tenant consistent hashing to bound each replica to `~62` primary tenants, achieving a **`96.8%` HBM L1 Adapter Hit Rate** (`40` slots = `16.6 GB/GPU`), reducing active adapters per batch to **`3.4` (`24.8 ms` P99 TPOT, only `+7.8%` vs. merged base)**, and overlapping `56 GB/s` dual-PCIe Gen5 prefetch from **`512 GB` Host Pinned DDR5 L2** to hide `92%` of swap latency (**`1.2 ms` effective stall, `285 ms` P99 TTFT, `99.4%` Goodput**), saving **`87.5%` GPUs (`$1.86M/yr`)** vs. Top-64 Dedicated Pods!

| Metric / Dimension | Arch A: Dedicated Merged Pods (Top-64 Only, `128× H200`) | Arch B: Naive Uncached Disk/NFS Swapping (`16× H200`) | Arch C: Stateless Round-Robin Multi-LoRA (`20× H200`) | **Arch D (Recommended): Tenant-Affinity + 3-Tier S-LoRA Pool (`16× H200`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Tenants Supported** | `64` / `500` (Drops `436` tenants) | `500` | `500` | **`500` (`100%` Tenant Coverage)** |
| **Total H200 GPUs Required** | `128 GPUs` (`1,000` for all 500) | `16 GPUs` (`TP=2 × 8`) | `20 GPUs` (`TP=2 × 10`) | **`16 GPUs` (`TP=2 × 8`, `-87.5%` vs A)** |
| **HBM L1 Slots / Hit Rate** | `1` (`100%` Static) | `8` slots / **`42.5%`** | `32` slots / **`68.2%`** | **`40` slots (`16.6 GB/GPU`) / `96.8%`** |
| **Active Adapters per Batch** | `1.0` | `12.6` | `14.2` | **`3.4` (High Tenant Locality)** |
| **LoRA Kernel TPOT Overhead** | `0.0%` | `+153.9%` | `+66.1%` | **`+7.8%` (Grouped BGMV Efficiency)** |
| **P99 Swap Stall / P99 TTFT** | `0 ms` / `260 ms` | `662.0 ms` / **`1,840 ms`** ❌ | `28.4 ms` / `510 ms` ⚠️ | **`1.2 ms` (Async Prefetch) / `285 ms` ✅** |
| **P99 TPOT / SLA Goodput** | `23.0 ms` / `82.4%` | `58.4 ms` / **`41.8%`** ❌ | `38.2 ms` / `78.5%` ⚠️ | **`24.8 ms` / `99.4%` ✅** |
| **Annual GPU Infrastructure Cost** | `$2,129,920 / yr` | `$266,304 / yr` | `$332,880 / yr` | **`$266,304 / yr` (Saves `$1.86M/yr`)** |

---

## 2. Five High-Stakes Solution Architect Deep-Dive Q&As

### Q1: How large is an enterprise `r=64` LoRA adapter on `Llama-3.3-70B`, and how do we partition a `141 GB` H200 across Base Weights, KV Cache, and the L1 LoRA Pool?

Production LoRA adapters for reasoning and domain compliance attach **`rank r = 64`** across all **`7` linear projections (`q/k/v/o/gate/up/down`)** in all `80` layers of `Llama-3.3-70B` ($d_{\text{model}}=8192, d_{\text{kv}}=1024, d_{\text{ffn}}=28672$):

1. **Exact Parameter Count per Adapter**:
   $$\text{Params}_{\text{layer}}(r=64) = 2(8192\times 64\times 2)_{\text{q,o}} + 2(8192\times 64 + 64\times 1024)_{\text{k,v}} + 3(8192\times 64 + 64\times 28672)_{\text{MLP}} = 10.355\text{M}$$
   Across `80` layers, a single adapter contains **`830.47M parameters`**.
2. **Byte Footprint & `TP=2` Sharding**:
   - In `BF16` (`2 B/param`): **`1.661 GB`** per adapter (`0.830 GB/GPU` on `TP=2`);
   - In `FP8` (`1 B/param`): **`0.830 GB`** per adapter (**`0.415 GB/GPU` on `TP=2`**);
   - All `500` adapters total **`415.0 GB` (`FP8`)** — impossible to fit in GPU HBM alone, but easily pinned inside a single 8-GPU host's **`1,024 GB` DDR5 RAM**.
3. **Per-GPU `141 GB H200` (`TP=2`) Memory Budget**:
   - **Shared `70B-FP8` Base Model (`TP=2` shard)**: **`35.0 GB`**
   - **HBM L1 Unified Paged Adapter Pool (`40` slots × `0.415 GB`)**: **`16.6 GB`**
   - **Paged KV Cache Pool**: **`78.4 GB`**
   - **Activations, CUDA Graphs & NCCL Buffers**: **`11.0 GB`**

---

### Q2: How does Multi-LoRA batch requests from different tenants in a single forward pass, and what governs `S-LoRA / Punica` kernel overhead?

Instead of merging weights ($W'_i = W_0 + B_i A_i$), Multi-LoRA exploits **Additive Decomposition**:

$$Y_i = X_i W_0 + (X_i B_i) A_i$$

- **Shared Base GEMM ($X W_0$)**: All $B$ requests in the continuous batch execute a single dense FP8 Tensor Core GEMM against the shared base weights $W_0$ at full MFU.
- **Segmented-BGMV Adapter Delta ($\sum (X_i B_i) A_i$)**: `Punica` and `S-LoRA` gather tokens belonging to the same adapter $i$ from paged HBM slots and run rank-$r$ low-rank projections.
- **The Adapter Fragmentation Cliff**:
  - When active distinct adapters per batch **$K_{\text{active}} \le 4$**, requests share adapters and execute as high-throughput Grouped GEMMs, adding only **`+7.8%` TPOT overhead (`23.0 ms → 24.8 ms`)**.
  - Under stateless `Round-Robin`, **$K_{\text{active}} = 14.2$** distinct adapters per batch reduces each adapter sub-batch to `1–2` tokens, inflating gather-scatter overhead to **`+66.1%` (`38.2 ms`)**.

---

### Q3: How does Bounded-Load Tenant+Prefix Consistent Hashing ($c=1.25$) simultaneously solve L1 cache thrashing and BGMV fragmentation?

Under Zipf popularity ($\alpha=1.15$), the **Top-32 tenants drive `76.4%`** of traffic and the **Next-128 drive `19.2%`**. Routing via `Hash(Tenant_ID)` with load bound $c=1.25$ across `8` `TP=2` replicas:
1. **Shrinks per-replica working set by `8×`**: Each replica serves `~62` primary tenants (`~20` hot/warm), allowing a `40`-slot HBM L1 pool to capture a **`96.8%` L1 hit rate** (up from `68.2%`).
2. **Coalesces batch adapter diversity**: Active distinct adapters per batch drop from **`14.2` to `3.4`**, cutting `P99 TPOT` by **`35.1%` (`38.2 ms → 24.8 ms`)** while boosting prefix-cache hit rates.

---

### Q4: How does Host Pinned DDR5 L2 + Async Dual-PCIe Gen5 Prefetch hide `92%` of cold-adapter swap latency?

When a `3.2%` L1 miss occurs, loading `0.415 GB/GPU` (`TP=2`) from **Pinned Host DDR5 RAM** across each GPU's dedicated `PCIe Gen5 x16` link (`28 GB/s/GPU` = **`56 GB/s` per `TP=2` pair**) takes:
$$T_{\text{PCIe\_raw}} = \frac{0.415\text{ GB}}{28\text{ GB/s}} = \mathbf{14.8\text{ ms}}$$
By issuing `cudaMemcpyAsync` on a dedicated DMA stream **as soon as the request enters the scheduler queue and tokenizer (`~13.6 ms` lookahead overlap)**, the effective stall on the prefill critical path drops to **`1.2 ms`** (`P99 TTFT = 285 ms`).

---

### Q5: What is the exact QPS threshold for promoting a VIP tenant from the Shared Multi-LoRA Pool to a Dedicated Merged Pod?

A single `TP=2 H200` replica saturates at **`~30.0 QPS`** (`L_in=2,048, L_out=384`). The **SA Promotion Rule** states:
$$\text{Promote Tenant } i \text{ to Dedicated Merged Pod iff } \text{QPS}_i > \mathbf{18.5\text{ QPS}} \quad (>60\% \text{ of one TP=2 replica})$$
Above `18.5 QPS`, a dedicated merged pod eliminates the `+7.8%` LoRA kernel tax and frees `16.6 GB` of HBM L1 capacity for KV cache; below `18.5 QPS`, the shared `S-LoRA` pool saves **`87.5%–98.4%`** in GPU fleet cost.

---

## 3. SA Pre-Production Verification Checklist

- [ ] **Pin All 500 Adapters in Host DDR5 RAM (`--max-cpu-loras 500`)**: Pre-warm all `415 GB` of `FP8` adapters into pinned host memory at node startup; never load adapters on the request path from NFS/S3.
- [ ] **Size HBM L1 Pool to `40` Slots (`--max-loras 40 --max-lora-rank 64`)**: Allocate `16.6 GB/GPU` on `TP=2 H200` to cover hot + warm tenant working sets per shard (`96.8%` L1 hit rate).
- [ ] **Enforce Gateway Tenant Consistent Hashing ($c=1.25$)**: Route by `x-tenant-lora-id` with bounded-load spillover (`1.25×` cap) so active adapters per batch stay $\le 4$.
- [ ] **Automate VIP Tenant Promotion (`> 18.5 QPS`)**: Trigger an alert or automated canary rollout of a dedicated merged-weight `TP=2` deployment whenever a single tenant sustains `> 18.5 QPS` for 15 minutes.
