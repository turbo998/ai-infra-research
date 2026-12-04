# Enterprise Multi-Turn `MCP` Agent Tool-Use & Stateful Session Architecture Guide: `Cloud Assistants/Responses API` vs. `Stateless Round-Robin` vs. `Two-Stage Tool Router + Tool-Wait DDR5 KV Offload + Envoy GIE Sticky Routing` Sizer (`#751`)

> **Language / 语言**: [简体中文](./enterprise-multiturn-mcp-agent-kv-offload-sticky-routing-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/multiturn-mcp-agent-kv-offload-sticky-routing-lab.html) · [🧮 Interactive HTML Sizer](../reports/enterprise-multiturn-mcp-agent-kv-offload-sticky-routing-sizer.html) · [🃏 7-Card 4:5 Visual Report](../reports/enterprise-multiturn-mcp-agent-kv-offload-sticky-routing-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_multiturn_mcp_agent_kv_offload_sticky_routing_sizer/run.py)

![Enterprise Multi-Turn MCP Agent KV Offload & Session-Sticky Routing Sizer Summary](../../assets/svg/enterprise-multiturn-mcp-agent-kv-offload-sticky-routing-sizer-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

When scaling an enterprise multi-turn Agent platform (`30 tasks/s × 8 MCP tool turns = 240 Turn-RPS`, `28,000` cumulative context tokens, average external SQL/REST tool execution wait $T_{\text{tool\_io}} = 4.2\text{ s}$ per turn), naive architectures hit three severe bottlenecks:

1. **Eliminating the `3.90×` Tool-Wait HBM KV Inflation via `<EOS_TOOL>` Async Host-DDR5 Swap**:
   - Holding HBM KV blocks pinned while waiting `4.2 s` for external tool APIs inflates active HBM sessions via `Little's Law` from `360` to **`1,356` concurrent sessions (`3,814 GB` KV)**.
   - Swapping KV blocks over `PCIe Gen5 x16` (`56 GB/s`, `4.8 ms` exposed) to **Host Pinned DDR5 DRAM (`LMCache / Mooncake / Dynamo NIXL`)** the instant `<EOS_TOOL>` is emitted frees **`73.5%` of HBM KV capacity**.
2. **Two-Stage `MCP` Tool Schema Routing (`6 Core + Top-6 Tail-Appended`) + `Envoy GIE` Session-Sticky Routing**:
   - Cuts tool schema tokens by **`-90.0%` (`18,000 → 1,800` tokens)** while keeping the static prefix hash `100%` intact (`94.6%` cross-turn KV hit), lifting first-pass tool accuracy from `83.2%` to **`97.4%`**, accelerating per-turn `P99 TTFT` by **`8.92×` (`1,650 → 185 ms`)**, and shrinking the fleet from `72× H200` down to **`20× H200` (`-72.2%`, saving `$3.39M` vs. stateless self-hosted and `$4.56M` vs. Cloud Agent APIs over 3 years)**.

---

## 📊 2. 4-Way Multi-Turn Agent Architecture Comparison Matrix (`240 Turn-RPS` · `8 Turns/Task`)

| Metric | 1. Cloud Managed Agent API<br>(`Assistants / Responses API`) | 2. Stateless Self-Hosted<br>(`Round-Robin` + All 120 Tools) | 3. Sticky Routing + HBM Pinned<br>(`Holds HBM During 4.2s Tool Wait`) | 4. `#751` Two-Stage MCP +<br>**`DDR5 Swap-on-Wait` + `Envoy GIE`** |
| :--- | :---: | :---: | :---: | :---: |
| **Cumulative Prefill Tokens / Task** | `126,400 Tok` | `248,000 Tok` ❌ | `25,600 Tok` | **`14,800 Tok` (`-94.0%` vs Stateless)** |
| **Concurrent HBM-Resident Sessions** | Cloud Managed | `480` | `1,356` ❌ *(74% Waiting on I/O)* | **`360` ✅ (`-73.5%` via DDR5 Swap)** |
| **Provisioned `H200` Fleet** | Cloud PAYGO | `72× H200` | `56× H200` | **`20× H200` (`-72.2%` GPUs)** |
| **Per-Turn `P99 TTFT`** | `680.0 ms` | `1,650.0 ms` ❌ | `245.0 ms` ✅ | **`185.0 ms` ✅ (`8.92×` faster)** |
| **First-Pass Tool Call Accuracy** | `84.5%` | `83.2%` ❌ | `84.5%` | **`97.4%` (`+14.2 pts`)** |
| **3-Year All-In TCO (`USD`)** | `$5,860,000` | `$4,697,568` | `$3,653,664` | **`$1,304,880` (Saves `$3.39M–$4.56M`)** |
| **Cost per 8-Turn Agent Task** | `$0.00206` | `$0.00165` | `$0.00128` | **`$0.00046 / task` (`4.48×` lower)** |

---

## ✅ 3. Pre-Production Architect Checklist

- [ ] **Append Dynamically Retrieved MCP Tool Schemas at the Tail of the Current Turn** (`Role-at-Tail`) so prior turns' Prefix Cache hashes never invalidate.
- [ ] **Offload Session KV to Host Pinned DDR5 Immediately Upon `<EOS_TOOL>`** whenever external tool latency exceeds `500 ms`.
