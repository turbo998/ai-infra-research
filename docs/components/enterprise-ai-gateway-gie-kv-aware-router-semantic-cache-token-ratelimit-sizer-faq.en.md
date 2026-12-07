# Enterprise AI Gateway (`Azure APIM` vs. `Envoy AI Gateway + K8s GIE` vs. `LiteLLM` vs. `Kong` vs. `Higress`), KV-Aware Routing & Entity-Verified Semantic Cache Sizer (#853)

> **Executive Summary (3-Minute Read)**: Placing a traditional stateless Round-Robin HTTP proxy or single-process Python gateway in front of **`1,500 QPS` of enterprise LLM traffic (`8,192` input tokens, `512` output tokens)** degrades performance across three dimensions: **(1) Stateless Round-Robin** scatters multi-turn and shared-template requests across replicas, dropping backend Prefix Cache hit rate from `88.2%` to **`54.0%`**; **(2) Naive Cosine-Only Semantic Caching** confuses queries that differ only by year, date, or account ID (`3.8%` cache poisoning rate); and **(3) Python GIL Streaming Contention** adds **`+18.5 ms`** of SSE token jitter, forcing **`64× H200` backend GPUs (`$4.61M` 3-year TCO)**. By deploying a **Dual-Tier `Azure APIM` (North-South Governance) + `Envoy AI Gateway` (`K8s GIE EPP` East-West KV-Aware Routing) + `2× L40S` Entity-Verified Semantic Cache**—which requires both `Cosine >= 0.95` and `100%` exact match on extracted dates/numbers/IDs—enterprises safely intercept **`28.0%` of traffic in `11ms` (`0.0%` poisoning)**, lift backend Prefix Cache hits to **`88.2%`**, cut streaming proxy jitter to **`+0.8 ms`**, and shrink the backend fleet from `64× H200` to **`28× H200 + 2× L40S` (`-56.2%` H200s, saving `$2.55M / -55.3%` over 3 years)**.

![Enterprise AI Gateway APIM / Envoy GIE / LiteLLM / Kong / Higress & KV Router Sizer](../../assets/svg/enterprise-ai-gateway-gie-kv-aware-router-semantic-cache-token-ratelimit-sizer-faq-summary.svg)

---

## 1. Executive Summary Card: 5-Gateway Comparison & Offload Matrix (`1,500 QPS`)

| Dimension | ⛔ Stateless Round-Robin + Python Proxy | ⚠️ Naive Vector-Only Semantic Cache | ✅ `Azure APIM + Envoy GIE + Dual-Gate Semantic Cache` (Target) | Architectural Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **Streaming Data-Plane Jitter** | `+18.5 ms` (Python GIL contention) | `+4.2 ms` | **`+0.8 ms` (C++ Envoy zero-copy SSE)** | Use C++/Rust data planes above `300 QPS` |
| **Semantic Cache Hit & Poisoning** | `0.0%` (disabled) | `32%` hit but **`3.8%` wrong dates/IDs!** | **`28.0%` hit in `11ms` with `0.0%` entity poisoning** | Enforce exact date/number/SKU regex gate |
| **Backend Prefix Cache Hit Rate** | `54.0%` (scattered across pods) | `54.0%` | **`88.2%` (`+34.2 pts` via `K8s GIE EPP` KV-Aware routing)** | Score by `0.7×Prefix_Match - 0.3×KV_Load` |
| **Backend Fleet & 3-Year TCO** | **`64× H200` (`$4.61M`)** | Unsafe for production | **`28× H200 + 2× L40S` (`$2.06M`, `-$2.55M / -55.3%` saved)** | Saves `36× H200` backend GPUs |

---

## 2. Companion Interactive Tools & Reproducible Model

- 📱 **468th Interactive H5 Learning Lab**: [`docs/h5/ai-gateway-gie-kv-router-semantic-cache-sizer-lab.html`](../h5/ai-gateway-gie-kv-router-semantic-cache-sizer-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-ai-gateway-gie-kv-aware-router-semantic-cache-token-ratelimit-sizer.html`](../reports/enterprise-ai-gateway-gie-kv-aware-router-semantic-cache-token-ratelimit-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-ai-gateway-gie-kv-aware-router-semantic-cache-token-ratelimit-sizer-cards.html`](../reports/enterprise-ai-gateway-gie-kv-aware-router-semantic-cache-token-ratelimit-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_ai_gateway_gie_kv_aware_router_semantic_cache_token_ratelimit_sizer/run.py`](../../experiments/enterprise_ai_gateway_gie_kv_aware_router_semantic_cache_token_ratelimit_sizer/run.py)
