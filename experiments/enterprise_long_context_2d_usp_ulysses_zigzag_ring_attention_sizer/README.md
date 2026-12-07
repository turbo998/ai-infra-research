# Experiment #851: Enterprise `128K–1M` Long-Context `2D USP` (`Intra-Node NVLink Ulysses` × `Cross-Node RDMA ZigZag Ring`) Sizer

Reproduces the quantitative metrics for Guide `#851` (`enterprise-long-context-2d-usp-ulysses-zigzag-ring-attention-sizer-faq.md`):
- **`2D USP` (`Ulysses=8` Intra-Node NVLink × `ZigZag Ring=2` Cross-Node RDMA) at `80 QPS @ 256K`**: Aligns `Ulysses=8` with $H_{kv}=8$ GQA heads (`1×` KV replication) and uses symmetric `ZigZag` chunk pairing (`[Chunk 0, Chunk 3]` vs. `[Chunk 1, Chunk 2]`) to eliminate the `50.0% → 0.0%` causal-mask triangle imbalance bubble.
- **TTFT & Fleet Impact**: Accelerates `256K` `P99 TTFT` **`11.82×` (`19.5s → 1.65s`)** and shrinks the serving fleet from `96× H200` (`$6.91M`) to **`24× H200` (`$1.73M`, saving `$5.18M / -75.0%` over 3 years)**.
