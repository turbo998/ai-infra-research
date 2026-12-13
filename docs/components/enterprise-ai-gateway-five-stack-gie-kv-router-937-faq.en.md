# Enterprise AI Gateway Five-Stack Selection (`Azure APIM` vs. `Envoy AI Gateway + K8s GIE` vs. `LiteLLM` vs. `Kong` vs. `Higress`), KV-Aware Prefix Routing & Dual-Gate Semantic Cache Guide (`#937`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-ai-gateway-five-stack-gie-kv-router-937-faq.md`)](enterprise-ai-gateway-five-stack-gie-kv-router-937-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#552`)**: **[Open 5-Gateway Selection Matrix, Multi-Pod Prefix Hit Decay & Dual-Gate Semantic Cache H5 Lab](../h5/ai-gateway-five-stack-gie-kv-router-937-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-ai-gateway-five-stack-gie-kv-router-937-sizer.html](../reports/enterprise-ai-gateway-five-stack-gie-kv-router-937-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-ai-gateway-five-stack-gie-kv-router-937-cards.html](../reports/enterprise-ai-gateway-five-stack-gie-kv-router-937-cards.html)**
> 🔗 **Related Deep Dives**: [PAYGO/PTU/K8s Crossover (`#936`)](enterprise-paygo-ptu-k8s-tco-crossover-spillover-936-faq.en.md) · [Gateway Foundation (`#917`)](enterprise-ai-gateway-apim-envoy-gie-litellm-kong-higress-917-faq.en.md)

![Enterprise AI Gateway 5-Stack Selection & KV-Aware Router Summary](../../assets/svg/enterprise-ai-gateway-five-stack-gie-kv-router-937-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Two-Tier Enterprise AI Gateway Reference Architecture (`North-South APIM/Higress` + `East-West Envoy AI Gateway + K8s GIE`)**:
   - **North-South Tier (`Azure APIM` / `Alibaba Higress`)**: Enforces Entra OAuth, `WCU` (`0.2:1:4`) weighted token budgets, and `85%` watermark `PTU ➔ PAYGO` cloud spillover;
   - **East-West K8s Tier (`Envoy AI Gateway + K8s GIE Endpoint Picker`)**: Replaces stateless Round-Robin across `8` replicas — restoring **Prefix Cache hit rate from `21.5%` to `88.2%` (`+66.7 pts`)** while C++ Envoy zero-copy streaming holds proxy SSE jitter at **`+0.8 ms`** (vs. `+18.5 ms` on Python proxies at `1,500 QPS`).
2. **Dual-Gate Entity-Verified Semantic Cache (`2× L40S`, `0.0%` Hallucination Leak)**:
   - Requiring both `Cosine ≥ 0.95` AND `100%` exact regex match on numbers/dates/IDs intercepts **`28.0%` of traffic in `11 ms` with `0.0%` cross-entity contamination**, cutting `P99 TTFT` **`7.47×` (`1,420 → 190 ms`)** and shrinking the `1,500 QPS` backend from `64× H200 ($4.61M)` to **`28× H200 + 2× L40S ($2.06M, saving $2.55M / -55.3%)`**.

| Gateway Stack | Data-Plane Language & Jitter (`@1.5K QPS`) | K8s KV-Aware Routing (`GIE`) | Cloud `PTU ➔ PAYGO` Spillover | Primary Enterprise Role |
| :--- | :--- | :--- | :--- | :--- |
| **`Azure APIM`** | Managed C#/.NET (`+1.8 ms`) | ⭐⭐ | **⭐⭐⭐⭐⭐ Native** | **North-South enterprise governance & Azure PTU spillover** |
| **`Envoy AI Gateway + K8s GIE`** | **C++ Envoy (`+0.8 ms` lowest)** | **⭐⭐⭐⭐⭐ Native `EPP`** | ⭐⭐⭐⭐ | **East-West K8s GPU cluster ingress & KV-aware routing** |
| **`LiteLLM Proxy`** | Python FastAPI (`+18.5 ms`) | ⭐⭐⭐ | ⭐⭐⭐⭐ | Dev/staging & `<300 QPS` rapid 100+ model prototyping |
| **`Kong AI Gateway`** | Nginx/Lua + Rust (`+1.2 ms`) | ⭐⭐⭐ | ⭐⭐⭐⭐ | Standardized Kong enterprise API estates |
| **`Higress`** | **C++ Envoy + Wasm (`+0.9 ms`)** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | Unified cloud-native K8s ingress + AI Wasm plugin mesh |

---

## ✅ 2. Pre-Production Checklist

- [ ] Replace stateless K8s `Round-Robin` with `Envoy AI Gateway + K8s GIE Endpoint Picker` (`Score = w_1·PrefixMatch - w_2·KV_Util - w_3·Queue`);
- [ ] Enforce Dual-Gate entity verification (`Cosine ≥ 0.95` + exact date/number/ID match) on all semantic caches.
