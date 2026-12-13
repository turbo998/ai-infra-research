# Enterprise Prefix Caching (`RadixAttention`), Static-First Prompt Engineering & Non-Prefix RAG KV Reuse (`CacheBlend`) Sizer (`#942`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-prefix-caching-radix-cacheblend-template-942-faq.md`)](enterprise-prefix-caching-radix-cacheblend-template-942-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#557`)**: **[Open Chained-Hash Audit, Static-First Prompt Ordering & CacheBlend H5 Lab](../h5/prefix-caching-radix-cacheblend-template-942-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-prefix-caching-radix-cacheblend-template-942-sizer.html](../reports/enterprise-prefix-caching-radix-cacheblend-template-942-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-prefix-caching-radix-cacheblend-template-942-cards.html](../reports/enterprise-prefix-caching-radix-cacheblend-template-942-cards.html)**
> 🔗 **Related Deep Dives**: [AI Gateway GIE Routing (`#937`)](enterprise-ai-gateway-five-stack-gie-kv-router-937-faq.en.md)

![Enterprise Prefix Caching, Static-First Prompt Engineering & CacheBlend Sizer Summary](../../assets/svg/enterprise-prefix-caching-radix-cacheblend-template-942-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **The Chained-Hash Law ($\text{Hash}(\text{Block}_k) = \text{Hash}(\text{Hash}(\text{Block}_{k-1}) \Vert \text{Tokens}_k)$)**:
   - Placing a dynamic timestamp or `session_id` on Line 1 of a `24,000`-token prompt invalidates `100%` of downstream block hashes, collapsing Prefix Cache hit rate to **`14.5%`** (`2,150 ms` `P99 TTFT`, `96× H200 = $6.91M`).
   - Enforcing a **4-Stage Static-First, Dynamic-Last Prompt Template** (`① Static System Prompt & Few-Shot ➔ ② Static Tool Schemas ➔ ③ Append-Only Chat History ➔ ④ Dynamic Timestamp & Current Query at Tail`) immediately lifts prefix hit rate to **`68.0%`**.
2. **`CacheBlend` (`15%` Selective Cross-Attention Recompute for Non-Prefix RAG Chunks)**:
   - Reusing pre-computed modular KV caches for retrieved RAG chunks by selectively recomputing only **`15%` high-attention-deviation tokens** lifts total effective KV reuse to **`89.4%`** (`21,012 ➔ 2,605` recomputed tokens/req, `-87.6%`), accelerating `P99 TTFT` **`10.24×` (`2,150 → 210 ms`)** and shrinking the `500 QPS` fleet from `96× H200 ($6.91M)` to **`24× H200 ($1.73M, saving -$5.18M / -75.0%)`**.

| Metric (`500 QPS @ 24K Input` RAG + Agent) | ⛔ Line-1 Timestamp + Unordered RAG | ⚠️ Static-First Prompt + Standard Radix | ✅ Static-First + `Envoy GIE` + `CacheBlend (15% Recompute)` | Architect Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **Effective KV Reuse Ratio** | `14.5%` | `68.0%` | **`89.4%` (`+74.9 pts`)** | **`-87.6%` Prefill compute** |
| **Recomputed Tokens per Request** | `21,012 Tokens` | `7,680 Tokens` | **`2,605 Tokens`** | **`8.07×` fewer Prefill FLOPs** |
| **`P99 TTFT` Latency** | `2,150 ms` | `640 ms` | **`210 ms` (`10.24×` faster)** | **Sub-second responsiveness** |
| **3-Year Fleet & Total TCO** | `96× H200` (`$6.91M`) | `40× H200` (`$2.88M`) | **`24× H200` (`$1.73M`)** | **Saves `$5.18M (-75.0%)`** |

---

## ✅ 2. Pre-Production Checklist

- [ ] Move all dynamic variables (`timestamp`, `user_id`, `request_id`) to the very end of the prompt template;
- [ ] Keep multi-turn chat history strictly `Append-Only` and enable `CacheBlend / LMCache` for non-prefix RAG chunks.
