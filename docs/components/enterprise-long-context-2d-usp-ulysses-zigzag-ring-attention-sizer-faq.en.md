# Enterprise `128K–1M` Long-Context 2D Unified Sequence Parallelism (`Intra-Node NVLink Ulysses` × `Cross-Node RDMA ZigZag Ring Attention`) Sizer (#851)

> **Executive Summary (3-Minute Read)**: Serving **`80 QPS` of `256K`-token (`262,144` tokens) enterprise legal, financial, and repository-level workloads** shifts `78%` of Prefill FLOPs into quadratic $O(S^2)$ attention. Using **sequential 1D Ring Attention** creates a **`50.0%` causal-mask idle bubble** (Chunk 0 attends to `1` block while Chunk 15 attends to `16` blocks), whereas stretching **1D DeepSpeed-Ulysses (`U=16 > H_kv=8`) across nodes** forces `2×` GQA KV head duplication and saturates cross-node RDMA with `All-to-All` barriers—pushing `256K` `P99 TTFT` to **`19.5 seconds`** and requiring **`96× H200` GPUs (`$6.91M` 3-year TCO)**. By deploying **2D Unified Sequence Parallelism (`2D USP = Intra-Node NVLink Ulysses=8 × Cross-Node RDMA ZigZag-Ring=2`)**—locking `Ulysses=8` inside the `900 GB/s` NVLink domain aligned with $H_{kv}=8$ (`1×` KV replication) and pairing symmetric chunks (`{Chunk 0, Chunk 3}` on Node 0 and `{Chunk 1, Chunk 2}` on Node 1 so both compute $1+4 = 2+3 = 5$ equal blocks with **`0.0%` causal bubble**)—enterprises accelerate `256K` `P99 TTFT` **`11.82×` (`19.5s → 1.65s`)** and shrink the fleet from `96× H200` to **`24× H200` (`-75.0%`, saving `$5.18M` over 3 years)**.

![Enterprise 128K-1M Long-Context 2D USP NVLink Ulysses x RDMA ZigZag Ring Sizer](../../assets/svg/enterprise-long-context-2d-usp-ulysses-zigzag-ring-attention-sizer-faq-summary.svg)

---

## 1. Executive Summary Card: Long-Context Sequence Parallelism Matrix (`80 QPS @ 256K`)

| Dimension | ⛔ Sequential `1D Ring Attention` | ⚠️ Cross-Node `1D Ulysses=16` ($U > H_{kv}$) | ✅ `2D USP` (`NVLink Ulysses=8 × RDMA ZigZag-Ring=2`) | Architectural Principle |
| :--- | :--- | :--- | :--- | :--- |
| **Causal-Mask Idle Bubble** | **`50.0%` idle bubble** | `0.0%` | **`0.0%` (Symmetric `{r, 2R-1-r}` ZigZag pairing)** | Equalizes lower-triangular FLOPs |
| **GQA-8 KV Head Replication** | `1×` | **`2×` (`U=16 > H_kv=8` wastes HBM)** | **`1×` (`U=8 == H_kv=8`, zero replication)** | Lock $U \le \min(8, H_{kv})$ inside NVLink |
| **256K First-Token Tail (`P99 TTFT`)** | `19.50 s` | `8.40 s` | **`1.65 s` (`11.82×` faster)** | Overlaps P2P ring with `FA-3 FP8` |
| **Serving Fleet & 3-Year TCO** | **`96× H200` (`$6.91M`)** | `56× H200` (`$4.03M`) | **`24× H200` (`$1.73M`, `-$5.18M / -75.0%` saved)** | Saves `72× H200` GPUs |

---

## 2. Companion Interactive Tools & Reproducible Model

- 📱 **466th Interactive H5 Learning Lab**: [`docs/h5/long-context-2d-usp-ulysses-zigzag-ring-sizer-lab.html`](../h5/long-context-2d-usp-ulysses-zigzag-ring-sizer-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-long-context-2d-usp-ulysses-zigzag-ring-attention-sizer.html`](../reports/enterprise-long-context-2d-usp-ulysses-zigzag-ring-attention-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-long-context-2d-usp-ulysses-zigzag-ring-attention-sizer-cards.html`](../reports/enterprise-long-context-2d-usp-ulysses-zigzag-ring-attention-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_long_context_2d_usp_ulysses_zigzag_ring_attention_sizer/run.py`](../../experiments/enterprise_long_context_2d_usp_ulysses_zigzag_ring_attention_sizer/run.py)
