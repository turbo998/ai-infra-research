# Enterprise Distributed Cross-Instance KV Cache Pool (`LMCache` / `Mooncake Store` / `NVIDIA Dynamo KVBM`) & Non-Prefix RAG Reuse (`CacheBlend`) Architecture Selection and Sizing Guide (`#677`)

> **Target Audience**: **Cloud & AI Solution Architects** designing enterprise LLM inference platforms, multi-turn Agent and multi-document RAG serving architectures, high-speed AI fabrics (`GPUDirect RDMA` / `NVMe GDS`), and GPU capacity sizers.  
> **Companion Artifacts**: [Interactive Distributed KV Pool Sizer (`HTML`)](../reports/enterprise-distributed-kv-cache-pool-lmcache-mooncake-sizer.html) · [7-Card 4:5 Visual Benchmark Report (`Cards`)](../reports/enterprise-distributed-kv-cache-pool-lmcache-mooncake-sizer-cards.html) · [Interactive H5 Study Lab (`H5 Lab`)](../h5/distributed-kv-cache-pool-lmcache-mooncake-sizer-lab.html) · [Reproducible Python Sizing Model (`run.py`)](../../experiments/enterprise_distributed_kv_cache_pool_lmcache_mooncake_sizer/run.py)

---

## ⚡ 3-Minute Executive TL;DR

When enterprise LLM workloads evolve from single-turn prompts into **multi-turn long-context Agents (`30–300s` user think-time intervals) + multi-document Retrieval-Augmented Generation (dynamically permuted RAG chunks)**, relying solely on local GPU HBM `Prefix Caching (RadixAttention / Automatic Prefix Caching)` hits two structural walls:
1. **The Think-Time Working Set Overflows Local HBM (The Capacity Eviction Wall)**: For `Llama-3.3-70B-Instruct (FP8)` with an average context length of `L_ctx = 24,576 tokens`, a single session's `FP8 KV Cache` consumes **`3.84 GB` (`3,840 MiB`)**. Across `1,500` active sessions within a `5-minute` user think-time window, the total KV working set reaches **`5.76 TB`**, whereas an entire `44× H200` (`22× TP=2` replicas) cluster provides only **`1.87 TB`** of unique HBM KV space—causing **58% of active multi-turn sessions to be evicted during user think-time** and forcing full Prefill recomputation on the next turn!
2. **Permuted RAG Chunks Break Strict Prefix Matching (The Non-Prefix Wall)**: Standard Prefix Caching requires contiguous matching starting strictly from Token `0`. If Turn 1 retrieves `[SysPrompt, Doc_A, Doc_B, Doc_C]` and Turn 2 retrieves `[SysPrompt, Doc_B, Doc_D, Doc_A]`, standard prefix cache **only hits `SysPrompt` (`7.8%` reuse)** even though `Doc_B` and `Doc_A` are already cached—because their token positions and cross-attention predecessors changed!

By deploying a **3-Tier Zero-Copy Distributed KV Cache Pool (`L1 GPU HBM3e` + `L2 400G GPUDirect RDMA Host Pinned DDR5 Pool via Mooncake Store / LMCache / NVIDIA Dynamo KVBM` + `L3 Local PCIe Gen5 NVMe via GPUDirect Storage GDS`)** combined with **`CacheBlend` Non-Prefix RAG Selective Re-Computation (`15%` high-divergence token recompute + on-the-fly RoPE delta rotation)**, an enterprise serving **`180 QPS`** achieves:
- **Overall Effective KV Reuse jumps from `14.5%` (stateless round-robin) / `42.0%` (sticky local HBM) to `91.4%`** (with non-prefix RAG chunk compute savings rising from `7.8%` to **`84.6%`** at `< 0.2%` F1 delta);
- **P99 TTFT drops from `2,680 ms` to `215 ms` (`12.47×` speedup)**, eliminating cross-instance cache-miss storms;
- **Required GPU fleet shrinks from `64× H200` to `20× H200` (`-68.75%` GPUs)**, cutting total annual TCO (including host DDR5 & NVMe expansion) from **`$1,065,088/yr` to `$358,480/yr` (saving `$706,608/yr` or `-66.3%`)**!

| Evaluation Dimension | Arch A: Stateless Round-Robin + Local HBM Only | Arch B: Envoy GIE Prefix Affinity + Local HBM Only | Arch C: `25GbE TCP / Redis` External KV Pool (Negative Trap) | Arch D: 3-Tier RDMA+GDS KV Pool + `CacheBlend` (Recommended) |
| :--- | :--- | :--- | :--- | :--- |
| **Routing & Cache Topology** | Stateless Round-Robin + Local Paged KV | Consistent-Hash Prefix Routing + Local HBM | Prefix Affinity + `25GbE TCP/Redis` Offload | **Global KV Directory + L1 HBM / L2 RDMA DDR5 / L3 GDS NVMe + CacheBlend** |
| **L1 / L2 / L3 Hit Breakdown** | `14.5%` / `0%` / `0%` | `42.0%` / `0%` / `0%` (`58%` evicted in think time) | `36.0%` / `44.0%` / `0%` | **`38.4%` (L1) + `41.2%` (L2 RDMA) + `11.8%` (L3 GDS)** |
| **Non-Prefix RAG Chunk Reuse** | `7.8%` (System Prompt only) | `7.8%` (Chunk permutation misses) | `7.8%` (Chunk permutation misses) | **`84.6%` (`CacheBlend` Chunk KV + 15% Selective Recompute)** |
| **Overall Effective KV Reuse** | `14.5%` | `42.0%` | `80.0%` (but pull is slower than compute!) | **`91.4%`** |
| **24K FP8 KV (`3.84 GB`) Pull Time** | Recompute `1,180.0 ms` | Recompute `1,180.0 ms` | ❌ **`1,745.5 ms` (`2.2 GB/s < B_crit`)** | ✅ **`43.1 ms` raw / `12.1 ms` exposed (`80-layer` pipeline)** |
| **P50 / P99 TTFT Latency** | `1,120 ms` / `2,680 ms` | `640 ms` / `1,340 ms` | `980 ms` / `1,920 ms` | **`92 ms` / `215 ms` (`12.47×` faster P99)** |
| **P99 TPOT / SLA Goodput** | `42.6 ms` / `41.2%` | `28.4 ms` / `74.8%` | `34.2 ms` / `58.4%` | **`16.4 ms` / `99.5%` (`TTFT ≤ 300ms & TPOT ≤ 25ms`)** |
| **Required H200 GPUs (`TP=2`)** | `64× H200` (`32` replicas) | `44× H200` (`22` replicas) | `52× H200` (`26` replicas) | **`20× H200` (`10` replicas, `-68.75%` GPUs)** |
| **Total Annual TCO (GPU + Storage)** | `$1,065,088 / yr` | `$732,248 / yr` | `$898,400 / yr` | **`$358,480 / yr` (saves `$706,608 / yr`)** |
| **Unit Cost (`$ / 1M Tokens`)** | `$0.225 / 1M Tok` | `$0.155 / 1M Tok` | `$0.190 / 1M Tok` | **`$0.076 / 1M Tok`** |

![Enterprise 3-Tier Distributed KV Cache Pool & CacheBlend Non-Prefix Reuse Architecture](../../assets/svg/enterprise-distributed-kv-cache-pool-lmcache-mooncake-faq-summary.svg)

---

## 🔍 6 Architecture Deep-Dive Questions & Back-of-the-Envelope Formulas

### Q1: Why does enabling vLLM/SGLang Prefix Caching plus Envoy GIE Prefix-Affinity Routing (Arch B) still plateau at `42%` cache hit rate under enterprise multi-turn Agent workloads?

**A: Because the "Active Multi-Turn Think-Time Working Set" is `3×` larger than total cluster HBM KV capacity, and bounded-load traffic spikes force overflow requests onto non-home replicas.**

Let us walk through the exact memory math for `Llama-3.3-70B-Instruct (FP8)` running on `TP=2 H200` replicas:
1. **Per-Token KV Cache Footprint ($b_{\text{kv}}$)**:
   $$b_{\text{kv}} = 2 \times L \times H_{\text{kv}} \times d_h \times \text{Bytes}_{\text{elem}} = 2 \times 80 \times 8 \times 128 \times 1\text{ B (FP8)} = 163,840\text{ B/tok} = 160\text{ KiB/tok}$$
2. **Single-Session KV Size at $S = 24,576$ Tokens ($V_{\text{kv}}$)**:
   $$V_{\text{kv}}(24,576) = 24,576 \times 160\text{ KiB} = 3,932,160\text{ KiB} = 3,840\text{ MiB} = 3.75\text{ GiB} \approx 3.84\text{ GB}$$
3. **5-Minute Active Working Set vs. Cluster HBM Pool**:
   With `1,500` active multi-turn sessions pausing `45–180s` between user turns inside a `5-minute` retention window:
   $$\text{WorkingSet}_{\text{5min}} = 1,500 \times 3.84\text{ GB} = 5,760\text{ GB} = 5.76\text{ TB}$$
   Each `TP=2 H200` replica (`2 × 141 GB` HBM3e, with $H_{\text{kv}}=8$ sharded across 2 GPUs) holds `85 GB` of unique KV cache after deducting `70B FP8` weights, activation buffers, and runtime overhead. Even across `22` replicas (`44× H200`), total cluster HBM KV capacity is only `1.87 TB` (`32.5%` of `5.76 TB`), causing **`58%` of sessions to be LRU-evicted before the user sends their next message**.

---

### Q2: Why does offloading KV Cache to an external Redis cluster over `25GbE TCP` (Arch C) make P99 TTFT `1.48×` slower than simply recomputing Prefill on the GPU?

**A: Because it violates the "Critical Offload Bandwidth Crossover Law ($B_{\text{link}} > B_{\text{crit}}$)".**

Pulling a KV tensor of volume $V_{\text{kv}}(S)$ over a storage/network link of effective bandwidth $B_{\text{link}}$ beats GPU Prefill recomputation $T_{\text{recompute}}(S)$ if and only if:

$$B_{\text{link}} > B_{\text{crit}}(S) = \frac{V_{\text{kv}}(S)}{T_{\text{recompute}}(S)}$$

For `Llama-3.3-70B-FP8` on `TP=2 H200` at $S = 24,576$ tokens ($T_{\text{recompute}} = 1,180\text{ ms}$, $V_{\text{kv}} = 3.84\text{ GB}$):
- **Break-Even Bandwidth Threshold**:
  $$B_{\text{crit}}^{\text{FP8}} = \frac{3.84\text{ GB}}{1.18\text{ s}} = 3.25\text{ GB/s}\quad(26.0\text{ Gbps})$$
- ❌ **Why `25GbE TCP + Redis` (`2.2 GB/s` effective) Fails**: Kernel socket copies, tensor serialization/deserialization, and pageable-to-pinned memory copies throttle single-stream throughput to `2.2 GB/s < 3.25 GB/s`. Pulling `3.84 GB` takes **`1,745.5 ms` vs. `1,180 ms` GPU recompute (`1.48×` slower)** while saturating host CPU cores to `94%`.
- ✅ **Why `L3 PCIe Gen5 NVMe via GPUDirect Storage (GDS)` (`28.0 GB/s`) Wins**: Direct DMA from `8× Gen5 NVMe RAID0` into GPU HBM3e pulls `3.84 GB` in **`137.1 ms` raw** (`8.6×` faster than recompute) and **`38.4 ms` exposed** after `80-layer` pipeline overlap ($\eta_{\text{pipe}} = 0.72$).
- 🚀 **Why `L2 400G GPUDirect RDMA Host Pinned DDR5` (`89.0 GB/s` dual-rail) Wins**: Zero-copy RDMA Read pulls `3.84 GB` in **`43.1 ms` raw** (`27.4×` faster than recompute) and only **`12.1 ms` exposed** on the critical TTFT path!

---

### Q3: How do `LMCache`, `Mooncake Store`, and `NVIDIA Dynamo KVBM` compare, and how should Solution Architects combine them?

**A: They address three complementary layers of the disaggregated KV stack:**
- **`LMCache` (+ `CacheBlend`)**: **Engine-level KV Connector & Non-Prefix Chunk Blending Engine**. Integrates into vLLM's `KVConnector` API, chunks KV tensors into `256-token` blocks, applies dynamic RoPE delta rotation, and runs `CacheBlend` selective cross-attention recomputation (`15%` tokens) so permuted RAG document chunks reuse pre-computed KV.
- **`Mooncake Store & Transfer Engine`**: **Distributed Zero-Copy RDMA Memory Data Plane**. Pools pinned host DDR5 DRAM and local NVMe across all GPU nodes into a global RDMA address space with multi-NIC striping (`89 GB/s` per `TP=2` replica).
- **`NVIDIA Dynamo KVBM (KV Block Manager) & KV Router`**: **Control-Plane Lifecycle Orchestrator & Locality-Aware Router**. Tracks block residency across `G1 (HBM) <-> G2 (Host DRAM) <-> G3 (Local/Network SSD)` and routes incoming requests to minimize remote RDMA transfers.

---

### Q4: How does `CacheBlend` raise non-prefix RAG KV reuse from `7.8%` to `84.6%` when retrieved document chunks arrive in different orders?

**A: By combining Position-Independent Chunk KV Storage, On-the-Fly RoPE Delta Rotation (`2.0%` cost), and Selective `15%` High-KV-Deviation (HKVD) Token Re-Computation (`13.4%` cost).**

When `[Doc_B, Doc_D, Doc_A]` are concatenated after `[SysPrompt]`, `CacheBlend`:
1. Shifts each chunk's pre-computed Key vectors by its runtime position offset $\Delta p$ using a fused RoPE rotation kernel;
2. Identifies the top `15%` tokens exhibiting the highest attention deviation in Layer 1 (typically cross-chunk pronouns, entity anchors, and boundary tokens);
3. In Layers `2..80`, streams the remaining `85%` of KV vectors directly from L2 RDMA / L3 GDS while computing QKV + attention only for the `15%` selected tokens—overlapping layer $i+1$ DMA transfers with layer $i$ sparse compute. This saves **`84.6%` of RAG Prefill FLOPs** and boosts total request KV reuse to **`91.4%`** with `< 0.2%` F1 accuracy delta.

---

### Q5: How do we size the 3-Tier KV Pool and GPU count for `180 QPS × 24,576 Context Tokens` step by step?

1. **L1 HBM3e Tier (`10× TP=2 = 20× H200`)**: `85 GB/replica × 10 = 850 GB` unique KV pool (`38.4%` immediate turn-to-turn hit rate).
2. **L2 Host Pinned DDR5 RDMA Tier (`3 Nodes × 1.5 TB = 4.5 TB`)**: Holds the entire `5.76 TB` (`3.6 TB` deduplicated) 5-minute active session working set over `400G GPUDirect RDMA` (`+41.2%` hit rate, `12.1 ms` pipelined pull).
3. **L3 PCIe Gen5 NVMe GDS Tier (`3 Nodes × 30.7 TB = 92.1 TB`)**: Stores `30-min` paused sessions and `288,000` pre-computed enterprise RAG chunks (`+11.8%` hit rate, `38.4 ms` pipelined pull).
4. **Prefill & Decode GPU Count**: With `91.4%` total effective reuse, un-reused Prefill drops from `3.78M tok/s` (`32` replicas) to `380.4K tok/s` (`4` replicas). Decode concurrency (`1,062` in-flight requests at `118.5` safe sessions/replica) requires `9` replicas + `1` HA spare = **`10× TP=2` replicas (`20× H200`)**, saving **`44× H200` (`$706,608/yr`)** versus stateless serving.

---

### Q6: Production Readiness Checklist for K8s / AKS Deployment

- [ ] **Disable PCIe ACS in BIOS** so NIC↔GPU and NVMe↔GPU P2P DMA bypasses the CPU Root Complex.
- [ ] **Verify `nvidia-peermem` & `nvidia-fs` (`gdscheck -p`)** on all GPU worker nodes before enabling L2/L3 offload.
- [ ] **Enforce NUMA Alignment** between each `TP=2` GPU pair, its `400GbE` RDMA NIC, pinned host DDR5 hugepages, and local NVMe drives.
- [ ] **Enable `FP8 E4M3` KV Quantization** (`160 KiB/tok`) to halve `B_crit` from `6.51 GB/s` to `3.25 GB/s` and double L1/L2/L3 capacity.
- [ ] **Configure Async Layer-Wise Write-Through & Storage Circuit Breakers** (`> 25 ms` L2 pull timeout falls back cleanly to GPU Prefill recomputation).
