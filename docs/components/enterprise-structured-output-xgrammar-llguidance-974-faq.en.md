# Enterprise Structured Output & Zero-Overhead Constrained Decoding (**`XGrammar` vs. `llguidance` vs. `Outlines` vs. `Prompt Retry`**) Sizer (`#974`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-structured-output-xgrammar-llguidance-974-faq.md`)](enterprise-structured-output-xgrammar-llguidance-974-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#589`)**: **[Open 18.5% JSON Retry-Tax Elimination + Jump-Forward Speedup Calculator & XGrammar vs. llguidance Matrix H5 Lab](../h5/structured-output-xgrammar-llguidance-974-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-structured-output-xgrammar-llguidance-974-sizer.html](../reports/enterprise-structured-output-xgrammar-llguidance-974-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-structured-output-xgrammar-llguidance-974-cards.html](../reports/enterprise-structured-output-xgrammar-llguidance-974-cards.html)**
> 🔗 **Related Deep Dives**: [Agent Protocols MCP/A2A (`#956`)](enterprise-mcp-a2a-tool-rag-obo-governance-956-faq.en.md) · [Speculative Decoding MTP/PLD (`#941`)](enterprise-speculative-decoding-mtp-eagle3-pld-alpha-941-faq.en.md)

![Enterprise Structured Output & Constrained Decoding Summary](../../assets/svg/enterprise-structured-output-xgrammar-llguidance-974-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Prompt-Only JSON Retry Loops Waste `25%` of GPU Capacity (`8× H200 = $0.58M`)**:
   - Relying on system-prompt instructions alone for complex nested schemas suffers an **`18.5%` JSON syntax/enum failure rate**, triggering client retry loops that inflate P99 `E2EL` to `1,850 ms` and burn `32× H200 ($2.30M)`.
2. **Zero-Overhead Pushdown Automaton Masking (`XGrammar / llguidance`, `< 0.04 ms/tok`) + `Jump-Forward Decoding` (`32 → 24× H200`, Saving `-$0.58M / -25.0%`)**:
   - **`XGrammar` and `llguidance`** compile dynamic JSON schemas/CFGs in **`< 2 ms`**, overlap CPU logit-bitmask computation with GPU attention (`< 0.04 ms/tok`), and auto-fill deterministic JSON boilerplate keys (`"account_id": "`, **`28%` of JSON tokens**) via **Jump-Forward Decoding** — guaranteeing **`100.0%` valid JSON with zero retries**, running **`1.22×` faster than unconstrained decoding**, and shrinking the fleet from `32× H200 ($2.30M)` to **`24× H200 ($1.73M, saving -$0.58M / -25.0%)`**.

| Constrained Decoding Engine | Dynamic Schema Compile | Per-Token Mask Overhead | Recursive CFG / SQL Support | Best Enterprise Fit |
| :--- | :--- | :--- | :--- | :--- |
| **`XGrammar` (C++ Byte-Level PDA)** | **`1.8 ms`** | **`< 0.04 ms/tok` (Overlapped)** | **⭐⭐⭐⭐⭐ Full CFG** | **Default production engine for `vLLM V1` & `SGLang`** |
| **`llguidance` (Rust Earley CFG)** | **`1.2 ms`** | **`< 0.03 ms/tok` + Fast-Forward** | **⭐⭐⭐⭐⭐ Full EBNF / Lark** | **Ultra-dynamic per-request schemas & DSL/SQL grammars** |
| **Legacy Regex `FSM` (Early Outlines)** | `4,200 ms` | `+6.5 ms/tok` | ⭐⭐ (Regular languages only) | Static pre-compiled schemas only |
| **Prompt-Only + Retry Loop** | `0 ms` | `18.5%` retry waste | N/A (`81.5%` first-pass valid) | Anti-pattern — never use in production |

---

## ✅ 2. Pre-Production Checklist

- [ ] Standardize on **`--guided-decoding-backend xgrammar` (or `llguidance`)** and order JSON schema fields **Reasoning-First (`"thought_summary"` before `"decision_enum"`)** to preserve classification accuracy under logit masking.
