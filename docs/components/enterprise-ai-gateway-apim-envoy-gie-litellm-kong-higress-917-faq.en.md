# Enterprise AI Gateway Five-Stack Selection (`Azure APIM` vs. `Envoy AI Gateway + K8s GIE` vs. `LiteLLM` vs. `Kong` vs. `Higress`), KV-Aware Prefix Routing & Dual-Gate Semantic Cache Sizer (`#917`)

> 🌐 **Language**: **[简体中文 (`enterprise-ai-gateway-apim-envoy-gie-litellm-kong-higress-917-faq.md`)](enterprise-ai-gateway-apim-envoy-gie-litellm-kong-higress-917-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#532`)**: **[Open Enterprise AI Gateway 5-Stack Comparison, K8s GIE KV Routing & Dual-Gate Cache H5 Lab](../h5/ai-gateway-apim-envoy-gie-litellm-917-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-ai-gateway-apim-envoy-gie-litellm-kong-higress-917-sizer.html](../reports/enterprise-ai-gateway-apim-envoy-gie-litellm-kong-higress-917-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-ai-gateway-apim-envoy-gie-litellm-kong-higress-917-cards.html](../reports/enterprise-ai-gateway-apim-envoy-gie-litellm-kong-higress-917-cards.html)**
> 🔗 **Related Deep Dives**: [PAYGO vs. PTU vs. K8s TCO (`#916`)](enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-faq.en.md) · [Zero-TTFT Guardrails (`#909`)](enterprise-zero-ttft-guardrails-reversible-pii-camel-909-faq.en.md)

![Enterprise AI Gateway Five-Stack Selection & KV-Aware Routing Summary](../../assets/svg/enterprise-ai-gateway-apim-envoy-gie-litellm-kong-higress-917-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Round-Robin L7 Proxies Destroy Multi-Replica LLM Performance (`Prefix Hit: 88.2% → 21.5%`)**:
   - Standard stateless load balancers spray multi-turn and RAG requests randomly across replicas, collapsing backend Prefix Cache hit rates to `21.5%` and inflating `P99 TTFT` `7.47×` (`190 ms → 1,420 ms`).
   - Deploying **Envoy AI Gateway with Kubernetes Gateway API Inference Extension (`K8s GIE Endpoint Picker`)** scores pods by $\text{Score}(p) = \alpha \cdot \text{KVPrefixMatch}(p) - \beta \cdot \text{WaitingTokens}(p)$, restoring **`88.2%` Prefix Cache hit rate** across the fleet with just **`+0.8 ms` C++ zero-copy SSE jitter**.
2. **Dual-Gate Entity-Verified Semantic Cache (`28.0%` Offload at `0.0%` Entity Hallucination)**:
   - Pure vector cosine caching (`>= 0.95`) suffers an `8.4%` cross-entity leak (e.g., matching `"2025 Q1 earnings"` with `"2026 Q1 earnings"`). Adding a **`1.2 ms` deterministic entity/date/number regex verification gate** on `2× L40S` intercepts **`28.0%` of `1,500 QPS` traffic in `11 ms` with `0.0%` entity bleed**, shrinking the backend cluster from `64× H200` (`$4.61M`) to **`28× H200 + 2× L40S` (`$2.06M`, saving `$2.55M / -55.3%`)**.

| Dimension | **Azure APIM (`GenAI`)** | **Envoy AI Gateway (`K8s GIE`)** | **LiteLLM Proxy** | **Kong AI Gateway** | **Higress (`Envoy Wasm`)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Data-Plane Runtime & SSE Jitter** | Managed Cloud (`+1.8 ms`) | **C++ Envoy + Go EPP (`+0.8 ms`)** | Python FastAPI (`+18.5 ms` @ high QPS) | OpenResty/Rust (`+2.1 ms`) | **C++ Envoy + Wasm (`+1.1 ms`)** |
| **K8s `GIE` KV-Aware Routing** | Session affinity | **⭐⭐⭐⭐⭐ Native K8s GIE standard** | Basic prefix hash | Plugin support | ⭐⭐⭐⭐ Native vLLM/SGLang metrics |
| **Cloud `PTU → PAYGO` Spillover** | **⭐⭐⭐⭐⭐ Native multi-region spillover** | ⭐⭐⭐⭐ Weighted upstream fallback | ⭐⭐⭐⭐⭐ 100+ LLM API adapters | ⭐⭐⭐⭐ Enterprise plugin | ⭐⭐⭐⭐ Native Bailian integration |
| **Primary SA Recommendation** | **North-South enterprise governance, Entra OBO & cloud PTU spillover** | **East-West K8s GPU cluster (`vLLM/SGLang`) KV-aware routing** | **Dev/R&D multi-model unification (`<300 QPS`) & virtual keys** | **Existing Kong Enterprise API estates** | **Cloud-native Istio/Wasm & MCP Server hosting** |

---

## ✅ 2. Pre-Production Checklist

- [ ] **Pair North-South `Azure APIM` (auth, WCU quotas, PTU spillover) with East-West `Envoy AI Gateway (K8s GIE)`**;
- [ ] **Enforce the Dual-Gate Semantic Cache (`Cosine >= 0.95` AND `Exact Entity/Date/Number Match`)**;
- [ ] **Rate-limit tenants by Weighted Compute Units (`0.2× Cached In : 1× Uncached In : 4× Out`)** instead of raw request count.
