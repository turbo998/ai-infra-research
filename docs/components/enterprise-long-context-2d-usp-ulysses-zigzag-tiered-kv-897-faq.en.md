# Enterprise `128K–1M` Ultra-Long-Context Inference Architecture: 2D Unified Sequence Parallelism (`Intra-Node NVLink Ulysses=8 × Cross-Node RDMA ZigZag-Ring=2`), 3-Tier KV Cache Pool & `7:1 Hybrid / MLA` Sizer (`#897`)

> 🌐 **Language**: **[简体中文 (`enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-897-faq.md`)](enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-897-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#512`)**: **[Open 2D USP (Ulysses×ZigZag-Ring), 3-Tier KV Offload & 1M Context Sizer H5 Lab](../h5/long-context-2d-usp-ulysses-zigzag-897-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-897-sizer.html](../reports/enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-897-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-897-cards.html](../reports/enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-897-cards.html)**
> 🔗 **Related Deep Dives**: [PD Disaggregation (`#890`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq.en.md) · [MiniMax MFlashKV Deep Dive (`#888`)](minimax-mflashkv-model-storage-codesign-nvme-rdma-faq.en.md) · [3-Watermark GPU Sizer (`#893`)](enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-faq.en.md)

![Enterprise 128K-1M Long Context 2D USP & 3-Tier KV Offload Summary](../../assets/svg/enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-897-faq-summary.svg)

---

## 📌 Executive Summary (3-Minute Takeaways)

1. **Why 1D Sequence Parallelism Fails Across Nodes on `128K–1M` Contexts**:
   - **Pure `Ulysses` (`All-to-All` on heads)** requires $P_{\text{Ulysses}} \le H_{kv}$; stretching `Ulysses=16` across 2 nodes on a `GQA-8` ($H_{kv}=8$) model forces **`2×` redundant KV head duplication** and saturates inter-node NICs.
   - **Sequential `1D Ring Attention`** assigns early tokens $[C_0, C_1]$ (`1+2=3` causal blocks) to Node 0 and late tokens $[C_2, C_3]$ (`3+4=7` causal blocks) to Node 1, causing a **`50.0%` causal-mask compute bubble**.
2. **2D Unified Sequence Parallelism (`Intra-Node NVLink Ulysses=8 × Cross-Node RDMA ZigZag-Ring=2`)**:
   - Aligns intra-node `Ulysses=8` to $H_{kv}=8$ (`1.0×` zero KV duplication over `900 GB/s` NVSwitch) and pairs symmetric chunks **`{C0, C3}` (`1+4=5` blocks) vs. `{C1, C2}` (`2+3=5` blocks)** across nodes (`0.0%` causal bubble), accelerating `256K` `P99 TTFT` **`11.82×` (`19.50 s → 1.65 s`)**.
3. **$O(S)$ `L2 Host Pinned DDR5` KV Restore (`96 ms`) Is `100×` Faster Than $O(S^2)$ Prefill Recomputation (`9,600 ms`)**:
   - Compresses an `80 QPS @ 256K` enterprise fleet from `96× H200` (`$6.91M`) to **`24× H200` (`$1.73M`, saving `72× H200` / `-$5.18M` over 3 years)**.

| Core Metric (`80 QPS @ 256K Tokens`) | ⛔ Sequential `1D Ring=16` or Cross-Node `Ulysses=16` (`GQA-8`) | ⚠️ Intra-Node `TP=8` + Full Eviction Recompute | ✅ `2D USP (Ulysses=8 × ZigZag-Ring=2)` + `MLA/Hybrid FP8` + `L2 DDR5 Pool` | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Causal-Mask Compute Bubble** | `50.0%` | `0%` (cannot scale across nodes) | **`0.0%` (`{C0,C3}=5` vs. `{C1,C2}=5` symmetric pairing)** | **Zero causal imbalance** |
| **`256K` `P99 TTFT`** | `19.50 s` | `14.20 s` | **`1.65 s` (`11.82×` faster)** | **Sub-2s 256K first token** |
| **Multi-Turn `256K` KV Restore Time** | `9,600.0 ms` ($O(S^2)$ recompute) | `9,600.0 ms` | **`96.0 ms` ($O(S)$ PCIe Gen5 zero-copy pull from Host DDR5)** | **`100.0×` faster wakeup** |
| **Fleet Size & 3-Year Total TCO** | `96× H200` (**`$6.91M`**) | `80× H200` (`$5.76M`) | **`24× H200` (`$1.73M`)** | **Saves `72× H200` (`-$5.18M`)** |

---

## ✅ Production Readiness Checklist

- [ ] **Cap intra-node `Ulysses` degree at $H_{kv}$ (`≤ 8` for `GQA-8`)** and use `ZigZag-Ring` across nodes;
- [ ] **Provision `2 TB` Host DDR5 per 8-GPU node** to back the `L2 Pinned DRAM` KV cache pool (`LMCache / Mooncake`);
- [ ] **Adopt `DeepSeek MLA FP8` (`9.0 GB @ 256K`) or `7:1 Hybrid Linear Attention` (`5.04 GB @ 256K`)** instead of uncompressed `GQA-8` (`42.95 GB @ 256K`).
