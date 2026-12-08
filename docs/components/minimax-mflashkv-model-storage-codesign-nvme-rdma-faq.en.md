# MiniMax MFlashKV Engineering Deep-Dive & Selection FAQ: Why Nobody Achieved Near-HBM SSD KV Offloading Before, and Its 4-Pillar Model-Storage Co-Design Solution

> 🌐 **Language / 语言**: **[简体中文 (`minimax-mflashkv-model-storage-codesign-nvme-rdma-faq.md`)](minimax-mflashkv-model-storage-codesign-nvme-rdma-faq.md)** | **English**
> 🎬 **Interactive Working-Principle Animation Lab**: **[Open MFlashKV 60fps H5 Animation & Capacity/TCO Sandbox](../h5/minimax-mflashkv-architecture-animation-lab.html)**
> 🔗 **Related Deep Dives**: [Tiered KV Cache Offload Selection](kv-cache-tiered-offload-selection-faq.en.md) · [Distributed KV Cache Pools (LMCache/Mooncake)](distributed-kv-cache-pool-lmcache-mooncake-vllm-production-stack-selection-faq.en.md) · [PD Disaggregation & KV Routing](pd-disaggregation-kv-offload-selection-faq.en.md) · [Long-Context Attention & Parallelism](long-context-attention-parallelism-selection-faq.en.md) · [DeepEP & GPU-Initiated RDMA (IBGDA)](moe-deepep-ibgda-nvshmem-alltoall-engine-selection-faq.en.md) · [InfiniBand vs. RoCEv2 Networking](ib-vs-ethernet-roce-selection-faq.en.md)

---

## 📌 Executive Summary

In **1M-context, multi-turn coding and long-horizon agentic serving** (such as DeepSWE traces on 3T-class MiniMax-M4, 68 layers), the median single session holds **`5.48 GB`** of KV cache. Serving `1,700–4,000` concurrent paused and active sessions requires **`9.4–21.9 TB`** of KV capacity—`2.4×–5.5×` larger than a `4 TB` host DRAM server. Meanwhile, storage economics span over two orders of magnitude: GPU HBM costs **`~$220/GB`**, host DRAM costs **`$10–$34/GB`**, and disaggregated NVMe SSD pools cost **`~$1.25/GB`** (**`~176×` cheaper than HBM**).

**Why did nobody previously achieve near-HBM performance when offloading KV cache to disaggregated remote SSDs?** Because prior systems (BaM, CoPilotIO, HiCache, Janus) treated the LLM as an **immutable black box**, colliding head-on with **three interlocked physical and algorithmic walls**:
1. **Disaggregated Small Random I/O & CPU/GPU Contention**: Remote 4 KiB reads over RoCEv2 double P50 latency (`32.3 μs` local → `65.6 μs` remote, P99 `82.4 μs`); 16 serial reads consume `802.1 μs` (an entire `812 μs` decode layer), while 256 B per-token reads inside 4 KiB NVMe pages waste **`93.8%`** of SSD bandwidth. CPU-driven `fio` saturates 8 SSDs at `20.6 MIOPS` while burning **`27.8–42.4` CPU cores**, and GPU lock-step polling (BaM) stalls SM compute during remote I/O waits.
2. **Indexer Compute & HBM Capacity Bottleneck**: Even with $O(Lk)$ sparse attention, $O(L^2)$ index scoring grows to **`56%`** (`BS=64`) and **`63%`** (`BS=128`) of 1M-context decode time. Unpooled FP4 index keys (`72 B/token/layer`) still take **`4.78 GiB/request`** at 1M context (`53%–95%` of HBM KV footprint), while naive 4× average pooling destroys RULER-32K multi-key retrieval (`81.8% → 28.2%`).
3. **Black-Box Lookahead-Accuracy Dilemma (Janus)**: Feeding unadapted earlier hidden states misses `12.4%–18.0%` median Top-$k$ blocks (`47%–54%` worst layer), dropping RULER-32K MK to `70.0%–74.8%`. Running a second exact indexer pass plus synchronous corrective reads puts SSD latency back on the critical path: **`20.5%–23.4%` read stall** and **`1.37×–1.64×`** slower step time.

**MiniMax MFlashKV's 4-Pillar Model-Storage Co-Design Solution**:
1. **2-Layer Pre-MoE Lookahead (`2-M`) Makes Early Selection Final**: Taps detached pre-MoE residual `sg(x_pre[l-2])` to drive layer `l`'s Index Branch, adapted via ~420B-token two-stage KL distillation (zero optimizer/LR reset). Eliminates the second indexer pass and all corrective reads, opening a **`1.5`-layer overlap window** (`T_MoE(l-2) + T_layer(l-1)`) while improving post-SFT DeepSWE (`40.22% → 43.48%`).
2. **Learned 4:1 Softmax Pool + FP4 Index Compression**: Per-layer learnable probe `q_hat_l` preserves salient keys across 4-token groups, shrinking 16-token block index metadata **`14.2×`** (`4,096 B` FP16 → `288 B`, or `18 B/token/layer`) so full-history indices stay 100% HBM-resident and finish within `T_MoE(l-2)`.
3. **4 KiB Page-Aligned Shared-KV + Single Global Exact-LRU Pool + Prefill Tail Warm-Up**: Shared-KV MQA packs `16 tokens × 256 B = 4,096 B` into **exactly 1× 4 KiB NVMe page (0% read amplification)**. An unpartitioned per-GPU Global Exact-LRU pool (CUDA Graph native) cuts busiest-layer SSD reads by **`30%`**, and Prefill Tail Warm-Up lifts Step-1 hit rate from **`0%` to `84%`**.
4. **Open-Source CPU-Bypass GPU-Driven Cross-Node RDMA-NVMe Engine (`MiniMax-AI/MFlashKV`, MIT)**: Kernel module `mflashkv_target.ko` exports 5 RDMA MRs per NVMe QP (up to 160 QPs + NVMe WRR QoS). Split async 2-kernel API (`submit_batches` / `finish_batches`) uses **chained one-sided RDMA WRs** (SQE Write → 8B ordering Read → `MLX5_WQE_CTRL_FENCE` Doorbell Write) to submit in **`16.22 μs`** (`3.4×` faster than unchained `55.26 μs`) with **zero CPU work and zero GPU spinning**, achieving **`53.8K tok/s`** at 1,920 DeepSWE sessions under `≤25 ms` P50 TPOT (`0.2%` stall—`1.39×` All-HBM, `1.25×` DRAM, `1.5–1.8×` Janus).

---

## Q1: Why Do Multi-Turn Agent Workloads Break Both HBM and 4 TB Host DRAM Servers?

Traditional single-turn chatbots keep active KV caches comfortably inside GPU HBM. Multi-turn coding agents (DeepSWE traces) fundamentally invert the memory working-set profile:

- **Massive Per-Session Footprint**: On 3T-class MiniMax-M4 (68 layers, 1M context), the median single DeepSWE session holds **`5.48 GB`** of KV cache.
- **Thousands of Paused Sessions Waiting on Tools**: Between LLM turns, agents pause for tens of seconds to minutes while executing builds, tests, or browser calls. Keeping `1,700–4,000` concurrent paused/active sessions warm avoids recomputing `100K+`-token prefills.
- **Capacity & TCO Cliff**: `1,700–4,000` sessions require **`9.4–21.9 TB`** of KV storage—exceeding a `4 TB` host DRAM server by **`2.4×–5.5×`**.

| Storage Tier | Typical Cost ($/GB) | Relative Cost vs. HBM | Typical Capacity / Node | Reality at 20 TB Concurrent Agent KV |
| :--- | :--- | :--- | :--- | :--- |
| **GPU HBM3e** | `~$220 / GB` | `1.0×` (Baseline) | `1.1 TB / 8-GPU` | Requires ~20× 8-GPU nodes just for KV residency; collapses at 1,152 sessions (`2.1K tok/s`) |
| **Host DRAM Pool (DDR5)** | `$10 – $34 / GB` | `6.5× – 22×` cheaper | `2 – 4 TB / node` | OOMs at 1,536 sessions (HiCache); scaling DRAM racks inflates BOM & power |
| **Disaggregated NVMe SSD Pool (MFlashKV)** | **`~$1.25 / GB`** | **`~176×` cheaper** | **`32 – 128+ TB / node`** | **Only cost-viable tier for 10–100+ TB multi-turn agent KV residency** |

---

## Q2: Why Did Nobody Achieve Near-HBM Performance on Remote SSD Offloading Before?

Prior systems—including GPU-initiated **BaM**, CPU-GPU cooperative **CoPilotIO**, DRAM-tiered **HiCache**, and speculative SSD-offloading **Janus**—assumed the model architecture and weights were **an untouchable black box**. That assumption traps any storage engine behind **three interlocked walls**:

```mermaid
flowchart TB
    BB["Black-Box SSD Offloading Assumption<br/>(Frozen Model Architecture & Weights)"] --> W1
    BB --> W2
    BB --> W3

    subgraph W1["Wall 1: Remote Small Random I/O & CPU/GPU Contention"]
        W1A["256B Token in 4KiB NVMe Page<br/>→ 93.8% SSD Bandwidth Wasted"]
        W1B["Remote RoCEv2 4KiB P50 = 65.6μs<br/>16 Serial Reads = 802.1μs ≈ 812μs Decode Layer"]
        W1C["CPU fio 20.6 MIOPS burns 27.8–42.4 Cores<br/>BaM Lock-Step Polling stalls GPU SMs"]
    end

    subgraph W2["Wall 2: Indexer Compute & HBM Footprint"]
        W2A["Sparse Attn = O(Lk), but Indexer = O(L²)<br/>1M Decode BS=128 → Indexer consumes 63% time"]
        W2B["Unpooled FP4 Index Keys (72B/tok/layer)<br/>4.78 GiB/req @ 1M (53%–95% of HBM KV quota)"]
        W2C["Naive 4× AvgPool dilutes salient keys<br/>RULER-32K MK collapses 81.8% → 28.2%"]
    end

    subgraph W3["Wall 3: Lookahead-Accuracy Dilemma (Janus)"]
        W3A["Unadapted Early Hidden States Miss<br/>12.4%–18.0% Median Top-k (47%–54% Worst Layer)"]
        W3B["Skip Correction: RULER-32K MK drops to 70.0%<br/>Unacceptable Accuracy Degradation"]
        W3C["2nd Exact Pass + Corrective Reads (Janus)<br/>20.5%–23.4% Read Stall, 1.37×–1.64× Slower Step"]
    end
```

### Wall 1: Remote Small Random I/O, Sub-Page Amplification & Control-Plane Contention
1. **Remote Latency Doubling & Serialization Collapse**: Local `fio QD1` 4 KiB read P50 is `32.3 μs`, but disaggregated RoCEv2 remote 4 KiB reads double P50 to **`65.6 μs`** (`82.4 μs` P99). Executing 16 serial remote reads takes **`802.1 μs`**, nearly consuming an entire `812 μs` decode layer. Only deep batching (64 blocks in one shot = `137.0 μs`, or **`2.14 μs` amortized/block**) makes SSD I/O hideable.
2. **93.8% Sub-Page Amplification**: Reading a `256 B` per-token KV entry from a `4 KiB` NVMe page wastes **`93.8%`** of flash and fabric bandwidth.
3. **CPU Saturation vs. GPU Spin-Wait**:
   - **CPU Proxy Path**: Even with interrupt coalescing, CPU-driven `fio` saturates at `20.6 MIOPS` across 8 SSDs while burning **`27.8–42.4` CPU cores**; remote CPU proxies add host DRAM bounce copies and software relay jitter.
   - **Prior GPU-Initiated Path**: **BaM** lets GPU warps drive NVMe directly, but uses **synchronous lock-step CQ polling**—freezing GPU compute warps for tens of microseconds. **CoPilotIO** still burns CPU cores and only addresses local PCIe SSDs.

### Wall 2: Sparse Indexer Compute & HBM Capacity Bottleneck
Sparse attention cuts main attention to $O(Lk)$, yet the indexer still scores all $O(L^2)$ historical tokens:
- **Compute Explosion at Long Context**: At 1M context, decode indexer share jumps from `16%` (`BS=2`) to **`56%`** (`BS=64`) and **`63%`** (`BS=128`); 16K append prefill indexer share climbs from `17%` (at 64K) to **`66%`** (at 1M).
- **HBM Footprint Inversion**: Even unpooled FP4 index keys (`72 B/token/layer` including 8 B scales, down from `256 B` FP16) grow to **`4.78 GiB/request`** at 1M context—consuming **`53%–95%`** of total HBM KV capacity once main KV is offloaded (vs. `0.27 GiB` for a 16K hot cache).
- **Naive Pooling Breaks Retrieval**: Applying standard `4× AvgPool` (e.g., Qwen3.8-Flash-Next style) washes out salient needle keys, crashing RULER-32K MK accuracy from **`81.8%` to `28.2%`**.

### Wall 3: The Black-Box Lookahead-Accuracy Dilemma (Janus)
Hiding `137+ μs` remote SSD fetches requires prefetching layers ahead of time. On frozen black-box models:
- Using unadapted earlier hidden states misses **`12.4%`** (`1-A`), **`16.0%`** (`2-M`), and **`18.0%`** (`2-A`) median Top-$k$ blocks—and **`47%–54%`** in the worst layers on MiniMax-M4.
- Consuming unadapted selections drops RULER-32K MK from `81.8%` to `74.8%` (`1-A`), `70.2%` (`2-M`), and `70.0%` (`2-A`).
- Adding a second exact indexer pass + corrective reads (Janus) puts remote SSD reads right back on the critical path, incurring **`20.5%–23.4%` read stalls** and **`1.37×–1.64×`** slower step latency.

---

## Q3: How Does MFlashKV Engineer the Solution? (4 Co-Design Pillars)

MFlashKV resolves all three walls simultaneously by co-designing the **sparse index lookahead, KV physical layout, GPU cache pool, and cross-node GPU-to-NVMe RDMA engine**.

```mermaid
gantt
    title Per-Step Decode Overlap: Black-Box Corrective Stall (Janus) vs. MFlashKV 1.5-Layer Async Pipeline
    dateFormat X
    axisFormat %s

    section Janus Black-Box Prefetch (20.5%-23.4% Critical-Path Stall)
    Layer l-2 Compute               :j1, 0, 100
    Layer l-1 Compute + Speculative :j2, 100, 200
    Layer l Exact Indexer (2nd Pass):crit, j3, 200, 240
    Layer l Corrective SSD Read STALL:crit, j4, 240, 325
    Layer l Main Attention & MoE    :j5, 325, 425

    section MFlashKV 2-M Co-Design Pipeline (Zero Corrective Reads, 0.2%-1.7% Stall)
    Layer l-2 Attn                  :m1, 0, 50
    Layer l-2 MoE (All-to-All)      :m2, 50, 100
    Layer l Indexer (4:1 FP4) <= T_MoE :active, m3, 50, 88
    submit_batches (16.22us GPU RDMA)  :milestone, m4, 88, 96
    Layer l-1 Full Compute          :m5, 100, 200
    Remote NVMe Autonomous DMA (0 CPU) :active, m6, 96, 192
    finish_batches (Fused CQ+SGL)   :milestone, m7, 192, 200
    Layer l Main Attention & MoE (Direct Hit) :m8, 200, 300
```

### Pillar 1: 2-Layer Pre-MoE Lookahead (`2-M`) Makes Early Selection Final
- **Tapping `sg(x_pre[l-2])`**: MFlashKV taps layer `l-2`'s detached pre-MoE residual stream (which retains **`0.85–0.90+`** cosine similarity to layer `l`'s input under target-layer RMSNorm) and routes it into layer `l`'s Index Branch (`H_I = 16` query heads, 1 shared key head `d_idx = 128`, exp-free max dot-product over 16-token blocks, `Top-k = 128`).
- **1.5-Layer Overlap Window**: Opens $A_l = T_{\text{MoE}}(l-2) + T_{\text{layer}}(l-1)$, governed by two clean scheduling invariants:
  - $T_{\text{sel}} \le T_{\text{MoE}}(l-2)$ (indexer overlaps layer `l-2` MoE all-to-all dispatch/combine);
  - $T_{\text{fetch}} \le T_{\text{layer}}(l-1)$ (remote SSD reads execute autonomously during full layer `l-1` compute).
  - Layers `0` and `1` remain permanently resident in GPU HBM.
- **Two-Stage Mid-Training Adaptation (~420B Tokens)**: With zero optimizer/LR reset, stop-gradient isolation on `sg(x_pre[l-2])`, and KL distillation against the Main Branch teacher, the model learns to treat `2-M` early selections as **final**—eliminating the second indexer pass and all corrective reads. Post-SFT accuracy actually improves: **DeepSWE `40.22% → 43.48%` (`+3.26 pts`)**, **AIME `87.39% → 88.52%`**, **MMMU-Pro `73.86% → 73.37%`**.

### Pillar 2: Learned 4:1 Softmax Pool + FP4 Index Compression (`14.2×` Smaller)
- Each layer learns a lightweight probe vector $\hat{q}_l$ that computes attention weights across every 4 consecutive index keys:
  $$w_{ij} = \operatorname{softmax}_j\!\left(\frac{\hat{q}_l \cdot k_{4i+j}^\top}{\sqrt{d_{\text{idx}}}}\right), \qquad \tilde{k}_i = \sum_{j=0}^{3} w_{ij} k_{4i+j}$$
- Preserves salient needle keys without AvgPool dilution, then quantizes to FP4 (`72 B / 4 tokens = 18 B/token/layer`).
- A 16-token block's index shrinks from **`4,096 B` (FP16)** → `1,152 B` (unpooled FP4) → **`288 B` (`14.2×` total reduction, `4×` over unpooled FP4)**. Full-history compressed indices stay 100% resident in HBM and complete scanning comfortably inside `T_MoE(l-2)`.

### Pillar 3: 4 KiB Page-Aligned Shared-KV + Global Exact-LRU Pool + Prefill Tail Warm-Up
1. **Exact 4 KiB Physical NVMe Alignment (`0%` Read Amplification)**:
   - Main Branch uses **Shared-KV MQA**: 128 query heads share a single `256`-dim FP8 vector (`64`-dim RoPE K + `192`-dim rotation-free V reused directly as V, cutting KV size `4×` vs. M3).
   - `16 tokens × 256 B = 4,096 B` = **exact 1× 4 KiB NVMe page**. Every remote page read carries 100% useful KV bytes.
2. **Single Unpartitioned Global Exact-LRU HBM Pool (CUDA Graph Native)**:
   - Replaces rigid per-layer HBM partitions with one global GPU pool backed by **256-slot cold-to-hot descriptors** (zero pointer chasing), **$O(1)$ generation invalidation**, a **3-stage GPU planner (`Resolve → Access → Emit`)**, and a **3-ring block table** captured cleanly inside CUDA Graph.
   - Lifts worst-layer hit rates (L5–L8 & L64) from **`85.2%` to `89.3%`** and slashes busiest-layer SSD reads by **`30%`**.
3. **Prefill Tail Warm-Up**:
   - During prefill, `atomicMax` tracks blocks selected by the trailing `min(L_ext, 512)` prompt tokens (capped at `512 MiB/req`) and preloads them over GPU-to-GPU RDMA before Decode Step 1.
   - Raises Step-1 HBM hit rate from **`0%` to `84%`** (`90%` by Step 2) and trims overall decode SSD traffic by **`25%`**.

### Pillar 4: Open-Source CPU-Bypass GPU-Driven Cross-Node RDMA-NVMe Engine (`MiniMax-AI/MFlashKV`, MIT)

```mermaid
sequenceDiagram
    autonumber
    participant GPU as GPU Warp (SM90+ DOCA GPUNetIO / Ascend 950 UDMA)<br/>Inside CUDA Graph / ACL Graph
    participant NIC as RoCEv2 / IB NIC
    participant Target as Storage Node RDMA NIC & mflashkv_target.ko<br/>(5 Exported MRs, 0% Runtime CPU)
    participant SSD as Exclusive Offline NVMe SSD (Up to 160 QPs + WRR QoS)

    Note over GPU: End of Layer l-2: invoke submit_batches (issue kernel)
    GPU->>NIC: Single Chained One-Sided RDMA Submission:<br/>(a) Unsignaled RDMA Write → 64B NVMe SQEs<br/>(b) Unsignaled 8B RDMA Read → SQ Region (PCIe Peer-DMA Ordering RTT)<br/>(c) MLX5_WQE_CTRL_FENCE RDMA Write → 4B SQ-Tail Doorbell
    NIC-->>Target: Bypasses remote CPU; lands directly in NVMe SQ & Doorbell BAR
    Note over GPU: Returns in 16.22 μs! Zero GPU spin!<br/>GPU immediately executes Layer l-1
    Target->>SSD: NVMe controller fetches 4 KiB KV pages autonomously
    SSD-->>Target: DMAs pages into staging slots (DRAM/HBM DMA-BUF) & writes CQ

    Note over GPU: End of Layer l-1: invoke finish_batches (finish kernel)
    GPU->>NIC: Fused Mode: Single Chained RDMA Read<br/>(CQ Snapshot + SGL Scatter-Gather Payload into reserved HBM slots)
    NIC-->>Target: Zero-copy payload delivery (saves 1 RTT)
    GPU->>GPU: Validate CID / Phase Bit / Status
    GPU->>Target: RDMA Write 4B CQ-Head Doorbell
    Note over GPU: Layer l Main Attention consumes HBM blocks with zero stall
```

- **Storage-Side Kernel Module (`mflashkv_target.ko`)**: Takes exclusive ownership of offline NVMe controllers, provisions up to **160 dedicated I/O QPs** (depth `256/512/1024/2048`), optionally enables **NVMe WRR QoS arbitration** (isolating High-priority reads from Low-priority FUA writes), and exports **5 RDMA Memory Regions per QP**: NVMe SQ, NVMe CQ, 4 KiB staging slots (DRAM or GPU HBM DMA-BUF), 4B SQ-tail doorbell, and 4B CQ-head doorbell. Zero per-I/O CPU cycles on either endpoint.
- **Split Asynchronous 2-Kernel API (`IoLink` / `IoBatch`)**: Captured inside CUDA Graph / ACL Graph without host sync or graph breaks:
  - `submit_batches` (`issue` kernel, one warp per link via DOCA GPUNetIO Verbs on NVIDIA SM90+ or UDMA/URMA on Huawei Ascend 950 AIV): constructs 64B NVMe commands and posts **3 chained one-sided RDMA WRs**—(a) unsignaled RDMA Write of SQEs → (b) unsignaled 8B RDMA Read of SQ region (PCIe peer-DMA ordering barrier) → (c) `MLX5_WQE_CTRL_FENCE` RDMA Write of 4B SQ-tail doorbell. Returns in **`16.22 μs`** (**`3.4×`** faster than unchained `55.26 μs`) with zero GPU spinning.
  - `finish_batches` (`finish` kernel): supports **`Fused`** (default: single chained RDMA Read of CQ snapshot + scatter-gather SGL payload into reserved HBM slots, eliminating 1 RTT) or **`Pipelined`** (CQ first, then ready pages); verifies CID/phase/status and rings 4B CQ-head doorbell.
- **Scaling & Production Reliability**: **`7.92×`** bandwidth scaling across 8 SSDs (`99%` linear); 32 GPU/SSD cross-node stress test across **`5.22M` calls** recorded **`0` errors and `0` service times `> 5 ms`** (P50/P99 increase only `6.6%`/`4.4%` from 1 to 32 pairs).
- **Hardware Outlook (Paper Sec. 9 — NIC-Attached SSDs)**: Attaching `4× x4` NVMe SSDs directly behind each paired NIC's 16 PCIe lanes enables up to **32 SSDs per 8-GPU server** while bypassing the CPU root complex entirely (vs. 32 shared host lanes today).

---

## Q4: Verified End-to-End Benchmarks (MiniMax-M4 · DeepSWE Agentic Traces)

Measured across `429` real DeepSWE sessions (`51,225` requests, `114.4K` avg prompt tokens) backed by `32` disaggregated NVMe SSDs across 4 nodes:

| Concurrent Sessions | Memory Tier Boundary | All-HBM (Throughput / P50 TPOT) | HiCache DRAM (Throughput / TPOT) | MFlashKV DRAM (Throughput / TPOT) | Janus Black-Box SSD (Throughput / TPOT / Stall) | **MFlashKV SSD (Throughput / TPOT / Stall)** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **768 sessions** | Fits in HBM | `38.8K tok/s` / `14.2 ms` | `38.5K` / `14.8 ms` | — | `22.6K` / `27.8 ms` / `23.4%` | **`38.5K tok/s` / `14.2 ms` / `1.7%` (99.3% All-HBM)** |
| **1,152 sessions** | Exceeds HBM | `2.1K tok/s` (collapse) | `38.6K` / `23.3 ms` | `42.9K` / `19.5 ms` | `27.0K` / `35.5 ms` / `22.7%` | **`47.6K tok/s` / `17.1 ms` / `0.8%`** |
| **1,536 sessions** | Exceeds DRAM | OOM | OOM | — | `31.8K` / `41.1 ms` / `20.5%` | **`51.6K tok/s` / `21.2 ms` / `0.3%`** |
| **1,920 sessions** | Heavy Pooled SSD | OOM | OOM | — | `35.7K` / `45.9 ms` (`42.9 req/s`) | **`53.8K tok/s` / `23.1 ms` (`70.0 req/s`) / `0.2%`** |

- **Under the `≤ 25 ms` Median TPOT SLA**: MFlashKV SSD reaches **`53.8K tok/s`**—**`1.25×`** MFlashKV (DRAM) (`42.9K`), **`1.39×`** All-HBM (`38.8K`) & HiCache (`38.6K`), and **`1.5×–1.8×`** Janus with **`48%–52%` lower TPOT**.
- **Why SSD beats All-HBM on Peak Throughput (`53.8K` vs `38.8K`)**: All-HBM caps concurrency at 768 sessions before running out of HBM, leaving Tensor Cores under-batched. Disaggregated SSD unlocks 1,920-session batch concurrency at `0.2%` read stall, driving compute into the high-batch throughput sweet spot.

---

## Q5: Solution Architect Decision Matrix & Adoption Trade-Offs

| Dimension | All-HBM | Tiered DRAM RDMA Pool (LMCache / Mooncake / HiCache) | Black-Box SSD Offload (Janus-Class) | **Model-Storage Co-Design SSD (MiniMax MFlashKV)** |
| :--- | :--- | :--- | :--- | :--- |
| **Best-Fit Scenario** | Short context / small working set (`< HBM`) | Serving frozen 3rd-party open/closed weights with `1–4 TB` working sets | Latency-tolerant batch/offline black-box long context (`TPOT >40 ms`) | **Model builders & large-scale multi-turn `128K–1M` Agent clouds (`10–100+ TB` KV)** |
| **Model Adaptation Required?** | No | No | No | **Yes (~420B-token mid-training for `2-M` index + 4:1 Softmax Pool)** |
| **Storage Media CapEx ($/GB)** | `~$220` | `$10–$34` | `~$1.25` | **`~$1.25` (0% 4 KiB page read amplification)** |
| **Max Throughput @ ≤25ms TPOT** | `38.8K tok/s` (caps at 768) | `38.6K–42.9K tok/s` (caps at 1,152) | Fails SLA (`27.8 ms` at 768) | **`53.8K tok/s` (1,920 sessions @ `23.1 ms`)** |
| **Data-Plane CPU Overhead** | `0` | Low–Moderate | High | **`0` (GPU-initiated chained RDMA to offline NVMe)** |
| **Hardware / Kernel Prerequisites** | Standard GPU | 100G–400G RoCEv2/IB | High-IOPS NVMe + proxy | **SM90+ DOCA GPUNetIO or Ascend 950 UDMA + `mflashkv_target.ko` + offline NVMe** |

### SA Recommendation
- **Frontier Model Builders & Agent Platform Owners**: Bake `2-M` lookahead indexing, 4:1 Softmax-FP4 compression, and 4 KiB page-aligned Shared-KV into next-generation `128K–1M` sparse model blueprints, paired with the MIT-licensed `MiniMax-AI/MFlashKV` I/O engine.
- **Enterprises Serving Off-the-Shelf Weights**: Do **not** deploy black-box layer-by-layer SSD offloading under interactive `<25 ms` TPOT SLAs; standardize on **MLA / FP8 KV + PD Disaggregation + Pinned DRAM RDMA pools (Mooncake/LMCache)** until co-designed `2-M` open weights ship natively.

---

## Q6: Pre-Production Engineering Verification Checklist

1. **Model & Mid-Training Gate**
   - [ ] Confirm KV block payload aligns exactly to `4,096 B` (`16 tokens × 256 B FP8`) to eliminate sub-page read amplification.
   - [ ] Reserve HBM capacity for permanent Layers `0–1` KV plus 100% HBM-resident 4:1 Softmax-FP4 indices (`288 B` per 16-token block).
   - [ ] Verify zero-regression accuracy on RULER-32K/128K MK, DeepSWE, and AIME without a second exact indexer pass.
2. **Storage Target & Kernel Module Gate**
   - [ ] Detach target NVMe namespaces from OS filesystems before binding `mflashkv_target.ko` exclusively.
   - [ ] Provision `≤160` QPs per drive with depth `256–2048` and enable NVMe WRR QoS separating High-priority reads from Low-priority FUA writes.
   - [ ] Verify PCIe topology affinity (RDMA NIC and NVMe drives under the same PCIe switch / NUMA root complex).
3. **GPU-Driven RDMA & CUDA Graph Gate**
   - [ ] Validate SM90+ DOCA GPUNetIO Verbs (`MLX5_WQE_CTRL_FENCE`) or Ascend 950 AIV UDMA/URMA firmware.
   - [ ] Benchmark `submit_batches` chained submission latency (`< 25 μs`, baseline `16.22 μs`) and confirm zero CUDA Graph breaks or host synchronizations across `Resolve → Access → Emit` + `submit_batches` + `finish_batches`.
   - [ ] Run multi-million-call cross-node soak testing confirming `0` CID/phase/status errors and `0` service times `> 5 ms`.
4. **Cache Pool & SLO Telemetry Gate**
   - [ ] Enable Global Exact-LRU + Prefill Tail Warm-Up (`min(L_ext, 512)`, `512 MiB/req` cap); track Step-1 hit rate (`≥ 80%`) and worst-layer hit rate (`≥ 88%`).
   - [ ] Alert whenever `T_sel > 0.9 × T_MoE(l-2)`, `T_fetch > 0.9 × T_layer(l-1)`, or read stall exceeds `2%`.

---

*Primary Sources: `MiniMax-AI/MFlashKV` (MIT License) & "MFlashKV: Model-Storage Co-Design for Disaggregated SSD KV Cache Offloading" (`docs/MFlashKV-MiniMax.pdf`, Dec 2026).*
