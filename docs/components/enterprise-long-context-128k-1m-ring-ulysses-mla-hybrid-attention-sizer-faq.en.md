# Enterprise Long-Context (`128K–1M Tokens`) Architecture & Context Parallelism Sizer Guide: `Standard GQA` vs. `DeepSeek MLA` vs. `Hybrid Linear Attention` × `Ring Attention` vs. `Ulysses` vs. `2D USP` (#792)

> **Language / 语言**: [简体中文](./enterprise-long-context-128k-1m-ring-ulysses-mla-hybrid-attention-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/long-context-128k-1m-ring-ulysses-mla-hybrid-attention-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-long-context-128k-1m-ring-ulysses-mla-hybrid-attention-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-long-context-128k-1m-ring-ulysses-mla-hybrid-attention-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_long_context_128k_1m_ring_ulysses_mla_hybrid_attention_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise Long-Context 128K-1M Architecture & 2D USP Context Parallelism Sizer Summary](../../assets/svg/enterprise-long-context-128k-1m-ring-ulysses-mla-hybrid-attention-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | Option A: Standard `GQA-8` (`FP16 KV`) + Intra-Node `TP=8` (No CP) | Option B: `GQA-8` (`FP8 KV`) + Cross-Node Pure `DeepSpeed Ulysses` (`CP=16`) | Option C: `DeepSeek MLA` (`FP8 KV`) + Cross-Node Pure `Ring Attention` (`CP=16`) | Option D: `MLA / 3:1 Hybrid Linear Attention` + **2D `USP` (`Ulysses=8` Intra-Node × `Ring=2` Inter-Node)** ✅ |
|---|---|---|---|---|
| **Target Enterprise Workload** | Full-repo code refactoring / 100-page legal & SEC filing audit (`120 QPS @ 256K` mean context, `1M` peak) | Same (sharding a single `256K–1M` sequence across `16× H200` / 2 nodes) | Same (`P99 TTFT ≤ 1,500ms` at `256K`, Decode `P99 ITL ≤ 15.0ms`) | Same (optimal `256K–1M` Prefill MFU, high-batch Decode, and lowest 3-year TCO) |
| **KV Cache Footprint per `256K` Request** | **`81.92 GB / req`** (`320 KB/tok` · 1 request exhausts an entire 80GB H100; forces `Batch=1`) | **`40.96 GB / req`** (`FP8 KV` `160 KB/tok`, but `Ulysses=16` exceeds `8` GQA KV heads, forcing KV replication) | **`9.00 GB / req`** (`MLA FP8` **`35.16 KB/tok`** — **`9.1×` smaller / `-89.0%`**) | **`9.00 GB / req` (MLA)** or **`2.40 GB / req` (`3:1` Hybrid Mamba/Linear + MLA, `-97.1%`)** |
| **Context Parallelism (`CP=16`) Bottleneck** | No `CP`: single-node `TP=8` takes **`14,800ms`** on quadratic `256K` attention (`82.4%` of FLOPs) | Cross-node `All-to-All` head transpose hits RDMA tail jitter & head-count ceiling (`TTFT = 4,850ms`) | `16` sequential P2P ring hops suffer small-chunk kernel launch overhead (`TTFT = 2,180ms`) | **Intra-node `900 GB/s NVLink` runs `Ulysses=8` (exact match to 8 KV heads) × Inter-node `400G RDMA` runs 1-hop ZigZag `Ring=2` (`100%` overlapped)** |
| **`256K` `P99 TTFT` & Decode `P99 ITL`** | `14,800ms` ❌ / `42.0ms` ❌ | `4,850ms` ❌ / `24.5ms` ❌ | `2,180ms` ⚠️ / `11.8ms` ✅ | **`1,120ms` ✅ (`13.2×` faster than baseline)** / **`9.2ms` ✅ (`108.7 tok/s`)** |
| **Fleet Required for `120 QPS @ 256K`** | **`192× H200` (24 nodes)** | **`144× H200` (18 nodes)** | **`96× H200` (12 nodes)** | **`64× H200` (8 nodes, `48P:16D` split · `-66.7%` GPUs, saving `128× H200`)** |
| **3-Year Total Cost of Ownership (TCO)** | **`$15.12M`** | **`$11.34M`** | **`$7.56M`** | **`$5.04M` (Saves `$10.08M / -66.7%` over 3 years)** |
| **Solution Architect Golden Rule** | **Never run `FP16/BF16 GQA` above `64K` context in production** | **Never set `Ulysses` degree $> N_{\text{kv\_heads}}$ (`8`) or run `Ulysses` across nodes** | **Pure `Ring` (`>4` hops) loses MFU on small sequence chunks** | **Mandate `MLA / Hybrid Linear Attention` + `2D USP` (`Ulysses=8` Intra-Node × ZigZag `Ring=2..4` Inter-Node)** |

---

## 2. Core Architectural Deep Dive: Quadratic Attention FLOPs, Linear KV Explosion & 2D Unified Sequence Parallelism (`USP`)

### Q1: Why does expanding context from `4K` to `256K` (`64×`) blow up single-request cost by `>120×`?
1. **Prefill Quadratic FLOP Dominance ($O(L^2)$)**:
   At $L = 4,096$, causal self-attention accounts for just **`6.8%`** of total Prefill FLOPs (`93.2%` is linear MLP/projection). At $L = 256,000$ (`62.5×` longer), self-attention FLOPs scale by $62.5^2 = \mathbf{3,906\times}$, consuming **`82.4%` of total Prefill compute** and stalling a single 8-GPU node for **`14,800ms`**.
2. **Decode Linear KV Bandwidth Starvation ($O(L)$)**:
   Standard `GQA-8` (`FP16`, `320 KB/tok`) requires **`81.92 GB` of KV Cache for a single `256K` request**, consuming `20.5ms` of HBM bandwidth per generated token just to read one request's history. Switching to **`DeepSeek MLA` (`FP8`, `35.16 KB/tok`)** shrinks `256K` KV Cache by **`9.1×` to `9.00 GB/req`**, while **`3:1 Hybrid Linear/Mamba-Attention`** (`Qwen3-Next / MiniMax-01 / Nemotron-H` style) reduces it to **`2.40 GB/req` (`-97.1%`)** and cuts quadratic Prefill FLOPs by **`-71.4%`**.

### Q2: Why does 2D Unified Sequence Parallelism (`USP = Intra-Node Ulysses × Inter-Node ZigZag Ring`) beat both pure `Ulysses` and pure `Ring Attention`?
- **Pure `DeepSpeed Ulysses` (`All-to-All` head sharding)** cannot scale past $N_{\text{kv\_heads}} = 8$ without duplicating KV heads, and its fine-grained `All-to-All` collectives stall over cross-node RDMA (`4,850ms` TTFT).
- **Pure `Ring Attention` (`CP=16`)** requires `15` sequential P2P ring steps where each chunk ($16\text{K}$ tokens) is too small to hide communication launch latency (`2,180ms` TTFT).
- **2D `USP` (`Ulysses=8` inside each 8-GPU `900 GB/s NVLink` node × `ZigZag Ring=2` across `400G RDMA` nodes)** maps the `All-to-All` transpose onto intra-node NVLink (`0` KV head duplication) and requires **only 1 cross-node P2P ring step** with symmetric ZigZag causal load balancing — achieving **`86.8%` MFU**, **`1,120ms` TTFT (`13.2×` speedup)**, and cutting the fleet from `192× H200` to **`64× H200 (-66.7%, saving $10.08M)`**.

---

## 3. Quantitative Decision Matrix (`120 QPS @ 256K` Mean Context · `1M` Peak)

| Metric | Option A: `GQA FP16` + `TP=8` | Option B: `GQA FP8` + Pure `Ulysses=16` | Option C: `MLA FP8` + Pure `Ring=16` | Option D: `MLA / Hybrid` + `2D USP (8×2)` ✅ |
|---|---|---|---|---|
| **KV Cache per `256K` Request** | `81.92 GB` | `40.96 GB` | **`9.00 GB`** | **`9.00 GB` (MLA) / `2.40 GB` (3:1 Hybrid)** |
| **KV Cache per `1M` Request** | `327.68 GB` (OOM) | `163.84 GB` | **`36.00 GB`** | **`36.00 GB` (MLA) / `9.60 GB` (3:1 Hybrid)** |
| **`256K` Prefill Effective MFU** | `31.0%` | `46.5%` | `64.2%` | **`86.8%`** |
| **`256K` `P99 TTFT` / Decode `P99 ITL`** | `14,800ms` / `42.0ms` ❌ | `4,850ms` / `24.5ms` ❌ | `2,180ms` / `11.8ms` ⚠️ | **`1,120ms` ✅ / `9.2ms` ✅** |
| **Total Fleet (`H200 GPUs`)** | `192× H200` | `144× H200` | `96× H200` | **`64× H200` (`48P:16D` · `-66.7%`)** |
| **3-Year Total TCO** | `$15.12M` | `$11.34M` | `$7.56M` | **`$5.04M` (Saves `$10.08M`)** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Isolate `>32K` Long-Context Traffic into a Dedicated `2D USP` Prefill Pool**: Never allow `256K–1M` requests to enter standard short-context (`<8K`) continuous batching queues.
- [ ] **2. Cap Intra-Node `Ulysses` Degree at $\min(8, N_{\text{kv\_heads}})$ and Use Inter-Node `ZigZag Ring` for Scale-Out**: Keep `All-to-All` strictly inside NVLink and enforce ZigZag striped token partitioning so causal attention FLOPs are `100%` balanced across all ring ranks.
- [ ] **3. Pair with 3-Tier `NVMe GDS` KV Offload (`#787`)**: Cache static `256K` repository/document KV blocks on local Gen5 NVMe (`42ms` `cuFile GDS` reload) so follow-up turns skip quadratic Prefill entirely.
