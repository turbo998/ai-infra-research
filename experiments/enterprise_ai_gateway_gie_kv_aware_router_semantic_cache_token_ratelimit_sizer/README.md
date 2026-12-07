# Experiment #853: Enterprise AI Gateway (`APIM` / `Envoy GIE` / `LiteLLM` / `Kong` / `Higress`), KV-Aware Routing & Semantic Cache Sizer

Reproduces the quantitative metrics for Guide `#853` (`enterprise-ai-gateway-gie-kv-aware-router-semantic-cache-token-ratelimit-sizer-faq.md`):
- **Entity-Verified Semantic Cache (`2× L40S`) + `K8s GIE EPP` KV-Aware Routing (`1,500 QPS`)**: Intercepts **`28.0%`** of traffic in `11ms` with **`0.0%` date/entity poisoning** while lifting backend Prefix Cache hit rate from `54.0%` to **`88.2%`** and cutting streaming proxy jitter from `+18.5ms` to **`+0.8ms`**.
- **Backend Fleet & TCO Impact**: Shrinks backend H200 fleet from `64× H200` (`$4.61M`) to **`28× H200 + 2× L40S` (`$2.06M`, saving `$2.55M / -55.3%` over 3 years)**.
