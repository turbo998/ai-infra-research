# Enterprise `128K–1M` Ultra-Long-Context Inference Architecture: 2D Unified Sequence Parallelism (`Intra-Node NVLink Ulysses=8 × Cross-Node RDMA ZigZag-Ring=2`) & 3-Tier KV Cache Pool Sizer (`#922`)

> 🌐 **Language**: **[简体中文 (`enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-faq.md`)](enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#537`)**: **[Open 128K–1M 2D USP (Ulysses × ZigZag-Ring) & 3-Tier KV Restore Sizer H5 Lab](../h5/long-context-2d-usp-ulysses-zigzag-922-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-sizer.html](../reports/enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-cards.html](../reports/enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-cards.html)**
> 🔗 **Related Deep Dives**: [TP/PP/DP/EP Parallelism (`#912`)](enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-faq.en.md) · [MiniMax MFlashKV Co-Design (`minimax-mflashkv-model-storage-codesign-nvme-rdma-faq.en.md`)](minimax-mflashkv-model-storage-codesign-nvme-rdma-faq.en.md)

![Enterprise 128K-1M Long Context 2D USP & Tiered KV Summary](../../assets/svg/enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Eliminating the `50.0% → 0.0%` Causal Mask Bubble via Symmetric `ZigZag-Ring` Pairing**:
   - In sequential 1D Ring Attention (`[C0, C1, C2, C3]`), causal masking means prefix chunk `C0` performs `1` unit of work while tail chunk `C3` performs `4` units—leaving early GPUs idle `50.0%` of the time.
   - **Symmetric `ZigZag` Pairing** assigns **`{C0, C3}` (`1 + 4 = 5` units)** to Node 0 and **`{C1, C2}` (`2 + 3 = 5` units)** to Node 1, balancing FLOPs `100%` and eliminating the causal bubble (`0.0%`).
2. **Respecting the `GQA-8` Head Boundary (`Intra-Node NVLink Ulysses=8 × Cross-Node RDMA ZigZag-Ring=2`)**:
   - Capping intra-node `Ulysses = 8` matches `GQA-8` (`8` KV heads) with **`1.0×` zero KV replication** over `900 GB/s` NVSwitch, while `ZigZag-Ring = 2` overlaps chunked KV transfers over `400G RDMA`, accelerating `256K` **`P99 TTFT` `11.82×` (`19.50 s → 1.65 s`)**.
3. **$O(S)$ Host DDR5 DMA Restore (`96.0 ms`) Beats $O(S^2)$ Prefill Recompute (`9,600 ms`, `100×` Faster)**:
   - Restoring `4.2 GB` of evicted `256K` KV blocks from pinned host DDR5 over `PCIe Gen5` takes just **`96.0 ms`**, shrinking an `80 QPS @ 256K` cluster from `96× H200` (`$6.91M`) to **`24× H200` (`$1.73M`, saving `$5.18M / -75.0%`)**.

| Metric (`80 QPS @ 256K` Context) | ⛔ 1D Sequential Ring + `Ulysses=16` + Recompute | ✅ **`2D USP (NVLink Ulysses=8 × RDMA ZigZag-Ring=2) + L2 DDR5`** | Architectural Gain |
| :--- | :--- | :--- | :--- |
| **Causal Mask Bubble & GQA KV Duplication** | `50.0%` bubble / `2.0×` KV duplication | **`0.0%` bubble (`{C0,C3}=5` vs `{C1,C2}=5`) / `1.0×` zero duplication** | **2× compute efficiency** |
| **`256K` P99 Time to First Token (`TTFT`)** | `19.50 s` | **`1.65 s` (`11.82×` faster)** | **Interactive 256K UX** |
| **Evicted `256K` Session Resume Latency** | `9,600 ms` ($O(S^2)$ recompute) | **`96.0 ms` ($O(S)$ PCIe Gen5 DMA from L2 DDR5)** | **`100.0×` faster resume** |
| **Required Fleet & 3-Year TCO** | `96× H200` (`$6.91M`) | **`24× H200` (`$1.73M`)** | **Saves `72 GPUs (-75.0%)` & `$5.18M`** |

---

## ✅ 2. Pre-Production Checklist

- [ ] **Cap intra-node `Ulysses` degree at `<= H_kv` (`8` for GQA-8)** and scale across nodes with **`ZigZag-Ring`**;
- [ ] **Mount a `1.5 TB/node` Pinned Host DDR5 L2 KV cache pool** to eliminate $O(S^2)$ long-context recomputation.
