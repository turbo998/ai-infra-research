# Enterprise Multi-Turn `MCP` Agent Tool-Wait `Little's Law` KV Inflation & `<EOS_TOOL>` Host Pinned DDR5 Zero-Copy Swap Sizer (#852)

> **Executive Summary (3-Minute Read)**: Serving **`250 Turn-QPS` of multi-turn enterprise `MCP / Function Calling` agents (`24,576` accumulated context tokens, `1.6s` GPU generation per turn followed by `4.5s` external SQL/ERP/Browser tool wait)** triggers a hidden **`3.81×` `Little's Law` HBM KV Explosion**: keeping KV blocks pinned in HBM during the `4.5s` external I/O pause inflates session residence time from `1.6s` to `6.1s` and balloons active HBM sessions from `400` to **`1,525` (`73.8%` of expensive HBM3e sits idle waiting on external HTTP calls!)**, requiring **`72× H200` GPUs (`$5.18M` 3-year TCO)**. Conversely, dropping KV during tool execution forces a `24K`-token Prefill recomputation on every turn (`1,580ms` P99 TTFT). By implementing **`<EOS_TOOL>` Immediate PCIe Gen5 DMA Swap to Host Pinned DDR5 (`5.2ms` async swap-out + `Envoy GIE` sticky pre-warm + Dynamic `Top-6` MCP Tool Schema Pruning)**, enterprises cut HBM residence time back to **`1.66s`**, shrink concurrent HBM KV slots by **`-72.8%` (`1,525 → 415`)**, accelerate turn-resume `P99 TTFT` **`8.78×` (`1,580 → 180ms`)**, and reduce the fleet from `72× H200` to **`20× H200` (`-72.2%`, saving `$3.74M` over 3 years)**.

![Enterprise Multi-Turn MCP Agent Tool-Wait Little's Law KV Inflation & DDR5 Swap Sizer](../../assets/svg/enterprise-agentic-mcp-tool-wait-littles-law-ddr5-kv-swap-sizer-faq-summary.svg)

---

## 1. Executive Summary Card: 3-Policy Agent Tool-Wait KV Matrix (`250 Turn-QPS @ 24K`)

| Dimension | ⛔ Pin HBM During `4.5s` Tool Wait | ⚠️ Evict & Recompute `24K` Every Turn | ✅ `<EOS_TOOL>` Host DDR5 DMA Swap + Sticky Pre-Warm (Target) | Architectural Formula & Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **Effective HBM Hold Time / Turn** | `6.10 s` (`1.6s` GPU + `4.5s` I/O wait) | `2.45 s` (includes full `24K` recompute) | **`1.66 s` (`1.6s` GPU + `5.2ms` async PCIe Gen5 DMA)** | Offloads `4.5s` I/O wait to `$4/GB` Host DDR5 |
| **Concurrent HBM Sessions ($B_{\text{HBM}}$)** | **`1,525` (`73.8%` waiting on external I/O!)** | `613` | **`415` (`-72.8%` active HBM KV slots)** | $B_{\text{HBM}} = \text{QPS}_{\text{turn}} \times T_{\text{HBM\_hold}}$ |
| **Turn-Resume Tail (`P99 TTFT`)** | `195 ms` | **`1,580 ms`** | **`180 ms` (`8.78×` faster via `5.2ms` DMA reload)** | $O(S)$ DMA reload is `120×` faster than $O(S^2)$ Prefill |
| **Serving Fleet & 3-Year TCO** | **`72× H200` (`$5.18M`)** | `56× H200` (`$4.03M`) | **`20× H200` (`$1.44M`, `-$3.74M / -72.2%` saved)** | Saves `52× H200` GPUs |

---

## 2. Companion Interactive Tools & Reproducible Model

- 📱 **467th Interactive H5 Learning Lab**: [`docs/h5/agentic-mcp-tool-wait-littles-law-ddr5-kv-swap-lab.html`](../h5/agentic-mcp-tool-wait-littles-law-ddr5-kv-swap-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-agentic-mcp-tool-wait-littles-law-ddr5-kv-swap-sizer.html`](../reports/enterprise-agentic-mcp-tool-wait-littles-law-ddr5-kv-swap-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-agentic-mcp-tool-wait-littles-law-ddr5-kv-swap-sizer-cards.html`](../reports/enterprise-agentic-mcp-tool-wait-littles-law-ddr5-kv-swap-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_agentic_mcp_tool_wait_littles_law_ddr5_kv_swap_sizer/run.py`](../../experiments/enterprise_agentic_mcp_tool_wait_littles_law_ddr5_kv_swap_sizer/run.py)
