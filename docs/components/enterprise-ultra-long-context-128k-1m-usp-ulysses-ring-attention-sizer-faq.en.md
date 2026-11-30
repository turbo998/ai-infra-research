# Enterprise `128K–1M` Ultra-Long-Context LLM Inference Parallelism & KV Sizer: Single-Node `TP=8` vs. `DeepSpeed-Ulysses (SP)` vs. `ZigZag Ring Attention (CP)` vs. `2D Hybrid USP` + `FP8 KV PD Disaggregation` (`#669`)

> **Reader's Guide (3 Minutes for Key Takeaways, 10 Minutes for `128K–1M` Long-Context Parallelism & KV Sizing Math)**
> - **Interactive H5 Study Lab**: [Open `ultra-long-context-128k-1m-usp-ulysses-ring-attention-sizer-lab.html`](../h5/ultra-long-context-128k-1m-usp-ulysses-ring-attention-sizer-lab.html)
> - **Interactive HTML Sizer**: [Open `enterprise-ultra-long-context-128k-1m-usp-ulysses-ring-attention-sizer.html`](../reports/enterprise-ultra-long-context-128k-1m-usp-ulysses-ring-attention-sizer.html)
> - **7-Card 4:5 Visual Deck**: [Open `enterprise-ultra-long-context-128k-1m-usp-ulysses-ring-attention-sizer-cards.html`](../reports/enterprise-ultra-long-context-128k-1m-usp-ulysses-ring-attention-sizer-cards.html)
> - **中文版本**: [阅读中文版指南 (`#669`)](./enterprise-ultra-long-context-128k-1m-usp-ulysses-ring-attention-sizer-faq.md)

![Enterprise 128K-1M Ultra-Long-Context USP & KV Sizer Summary](../../assets/svg/enterprise-ultra-long-context-128k-1m-usp-ulysses-ring-attention-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Overview)

When enterprise AI workloads scale context windows to **`128K–1M` tokens** (whole-repository coding agents, M&A legal due diligence, multi-hour earnings/video analysis), conventional single-node `TP=8` serving hits three hard architectural walls: **(1) The Quadratic $\mathcal{O}(S^2)$ Prefill TTFT Wall** — on `Llama-3.1-70B-Instruct (FP8)`, causal self-attention consumes `70.6%–90%+` of prefill FLOPs at `256K–1M` tokens, pushing single-node `8× H200 (TP=8)` `TTFT` to **`28.40 s` at `256K` and `118.00 s` at `1M`** (adding `DP` replicas never reduces single-request `TTFT`, while colocating long prefills spikes online decode `P99 TPOT` to **`640.0 ms`**); **(2) The GQA KV-Head Replication Wall in Pure Cross-Node `DeepSpeed-Ulysses`** — because `Llama-3.1-70B` has only $H_{kv}=8$ KV heads, scaling `Ulysses` to `SP=32` forces **`4.0×` KV head replication** (`1M` FP8 KV Cache explodes from `160 GB` to `640 GB`!) plus `160` cross-node `All-to-All` collectives per forward pass; and **(3) The Causal Triangle Imbalance in Naive Contiguous `Ring Attention`** — sequential chunking wastes **`43.8%` of cluster FLOPs** (`56.2%` balance efficiency) because early ranks compute nearly empty causal triangles while the final rank computes dense rectangles:

1. **Adopt `2D Hybrid Unified Sequence Parallelism (USP = Intra-Node NVLink Ulysses-8 × Inter-Node 400G RDMA ZigZag-Ring-4)` + `FP8 KV PD Disaggregation`**:
   - **Intra-Node Scale-Up (`900 GB/s NVLink`)**: Lock `DeepSpeed-Ulysses` to $U = \min(8, H_{kv}) = 8$ so `All-to-All` head transpositions stay strictly inside NVSwitch with **`1.0×` (zero) KV head replication**.
   - **Inter-Node Scale-Out (`400G RoCEv2 / InfiniBand`)**: Run **`ZigZag (Striped) Ring Attention` ($R=4$ nodes)**, pairing symmetric front and back sub-chunks $(i, 2R-1-i)$ on every rank to achieve **`98.5%` causal load balance** and **`97.8%` P2P KV ring overlap** with `FlashAttention-3`.
2. **Quantified Production Impact (`Llama-3.1-70B FP8`, `256K–1M` Contexts)**:
   - Cuts `256K` Prefill `TTFT` from `28.40 s` to **`1.85 s` (`15.35×` speedup)** and `1M` Prefill `TTFT` from `118.00 s` to **`7.40 s` (`15.95×` speedup)**.
   - Disaggregating a `32× H200` USP Prefill pool from an `8× H200` (`TP=8 FP8-KV`) Decode pool reduces total cluster size from `64× H200` to **`40× H200` (`-37.5%` GPUs, saving `$662,400/yr`)** while holding Decode `P99 TPOT` at **`14.2 ms` (`45.07×` lower tail latency)**.

---

## 2. Parallelism Architecture Comparison Matrix (`Llama-3.1-70B FP8`, `256K–1M` Context)

| Parallelism Topology | KV Head Replication ($H_{kv}=8$) | Causal Mask Balance Efficiency | `256K` Prefill `TTFT` | `1M` Prefill `TTFT` | `1M` FP8 KV Footprint | Online Decode `P99 TPOT` | Total `H200` Fleet (`2 QPS @ 256K`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **1. Single-Node `TP=8` × 8 Replicas (Colocated BF16 KV)** | `1.0×` | `100.0%` (1 node) | `28.40 s` ❌ | `118.00 s` ❌ | `320.0 GB` (BF16) | `640.0 ms` ❌ | `64× H200` (`$1.77M/yr`) |
| **2. Pure Cross-Node `DeepSpeed-Ulysses (SP=32)`** | **`4.0×` (`32 / 8`)** ❌ | `94.0%` | `3.42 s` ⚠️ | `14.80 s` ⚠️ | **`640.0 GB`** ❌ | `48.5 ms` | `56× H200` (`$1.55M/yr`) |
| **3. Naive Contiguous `Ring Attention (CP=32)`** | `1.0×` | **`56.2%` (`43.8%` idle)** ❌ | `3.95 s` ⚠️ | `16.20 s` ⚠️ | `160.0 GB` | `38.0 ms` | `48× H200` (`$1.32M/yr`) |
| **4. `2D Hybrid USP (Ulysses=8 × ZigZag-Ring=4)` + `FP8 KV PD`** | **`1.0×` (Zero)** ✅ | **`98.5%` (Striped)** ✅ | **`1.85 s`** ✅ | **`7.40 s`** ✅ | **`160.0 GB`** ✅ | **`14.2 ms`** ✅ | **`40× H200` (`$1.10M/yr`)** |

---

## 3. Pre-Production Checklist

- [ ] **Bound Intra-Node `Ulysses` Degree to $U \le H_{kv}$**: Never set `ulysses_degree > num_key_value_heads` (`8` on `Llama-3.1-70B` / `Qwen2.5-72B`) to prevent KV Cache replication blowup and cross-node `All-to-All` congestion.
- [ ] **Mandate `ZigZag / Striped` Partitioning for Inter-Node `Ring Attention`**: Replace contiguous sequence slicing with symmetric $(i, 2R-1-i)$ striped chunks to eliminate the `43.8%` causal mask triangle bubble.
- [ ] **Combine `2D USP` Prefill with `FP8 KV` PD Disaggregation**: Stream `FP8 E4M3` KV blocks (`40 GB` at `256K`, `160 GB` at `1M`) over GPUDirect RDMA to dedicated `TP=8` decode nodes so multi-second prefills never stall interactive token generation.
