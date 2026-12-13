# Enterprise Multi-Turn `MCP` Agent Tool-Wait `Little's Law` KV Explosion & `<EOS_TOOL>` Zero-Copy Host DDR5 Swap Sizer (`#923`)

> 🌐 **Language**: **[简体中文 (`enterprise-agent-mcp-tool-wait-littles-law-ddr5-kv-swap-923-faq.md`)](enterprise-agent-mcp-tool-wait-littles-law-ddr5-kv-swap-923-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#538`)**: **[Open Multi-Turn MCP Agent Tool-Wait Little's Law & DDR5 Zero-Copy Swap H5 Lab](../h5/agent-mcp-tool-wait-ddr5-kv-swap-923-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-agent-mcp-tool-wait-littles-law-ddr5-kv-swap-923-sizer.html](../reports/enterprise-agent-mcp-tool-wait-littles-law-ddr5-kv-swap-923-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-agent-mcp-tool-wait-littles-law-ddr5-kv-swap-923-cards.html](../reports/enterprise-agent-mcp-tool-wait-littles-law-ddr5-kv-swap-923-cards.html)**
> 🔗 **Related Deep Dives**: [TPM/TPS & Little's Law (`#915`)](enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-faq.en.md) · [128K–1M 2D USP & Tiered KV (`#922`)](enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-faq.en.md)

![Enterprise Multi-Turn MCP Agent Tool-Wait DDR5 KV Swap Summary](../../assets/svg/enterprise-agent-mcp-tool-wait-littles-law-ddr5-kv-swap-923-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why External Tool Waits (`4.5 s`) Create a `73.8%` HBM Idle Black Hole Under `Little's Law`**:
   - In a `24K`-context agent turn, GPU inference takes `1.6 s`, while waiting for external SQL/ERP/Web APIs takes `4.5 s`. Pinning KV in HBM across that wait inflates active sequences ($B_{\text{active}} = \lambda_{\text{turn}} \times W$) at `250 Turn-QPS` from `400` to **`1,525` slots (`73.8%` of HBM sitting idle waiting on HTTP)**.
2. **`<EOS_TOOL>` `5.2 ms` PCIe Gen5 Zero-Copy DDR5 Swap + MCP Pre-Warm (`72 → 20× H200`, `-$3.74M`)**:
   - Triggering an immediate `5.2 ms` `PCIe Gen5` DMA swap to pinned host DDR5 when `<EOS_TOOL>` is emitted—and pre-warming back to HBM via `Envoy GIE` sticky routing as soon as the tool HTTP header arrives—cuts active HBM slots to **`415` (`-72.8%`)**, accelerates resume `P99 TTFT` **`8.78×` (`1,580 ms → 180 ms`)**, and shrinks the fleet from `72× H200` (`$5.18M`) to **`20× H200` (`$1.44M`, saving `$3.74M / -72.2%`)**.

| Metric (`250 Turn-QPS @ 24K` · `1.6s` GPU + `4.5s` Tool Wait) | ⛔ Pin KV in HBM During Wait | ⚠️ Evict & Recompute Next Turn | ✅ **`<EOS_TOOL>` `5.2ms` DDR5 Swap + Pre-Warm** | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Effective HBM Residency ($W_{\text{HBM}}$)** | `6.10 s` | `2.95 s` | **`1.66 s` (`1.6s` GPU + `2×5.2ms` DMA)** | **`3.67×` shorter HBM hold** |
| **Active HBM Sequences (`B_active`)** | `1,525` slots (`73.8%` idle) | `738` slots | **`415` slots (`-72.8%`)** | **Frees `1,110` HBM slots** |
| **Next-Turn Resume `P99 TTFT`** | `175 ms` | `1,580 ms` ($O(S^2)$ stall) | **`180 ms` (`8.78×` faster than recompute)** | **Zero user-visible stall** |
| **Required Fleet & 3-Year TCO** | `72× H200` (`$5.18M`) | `44× H200` (`$3.17M`) | **`20× H200` (`$1.44M`)** | **Saves `52 GPUs (-72.2%)` & `$3.74M`** |

---

## ✅ 2. Pre-Production Checklist

- [ ] **Trigger async `PCIe Gen5` KV offload to pinned host DDR5 on `<EOS_TOOL>`** whenever external tool calls exceed `100 ms`;
- [ ] **Pair with `Envoy AI Gateway (K8s GIE)` sticky routing and HTTP-header pre-warm signals**.
