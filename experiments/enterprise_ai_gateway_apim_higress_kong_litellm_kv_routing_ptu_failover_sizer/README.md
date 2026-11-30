# `#684` Enterprise AI Gateway Architecture (`Azure APIM` vs. `Higress / Envoy AI Gateway` vs. `Kong AI` vs. `LiteLLM`), Prefix-Aware KV Affinity Routing, Pre-Tokenizer `TPM/WCU` Admission Control & `PTU → AKS → PAYGO` Failover Sizer

Reproducible analytical model for **Issue `#684`**, quantifying:

1. **4-Stack AI Gateway Comparison (`500 QPS` Peak / `6,000` Concurrent SSE Streams)**:
   - **Azure API Management (`APIM GenAI Gateway`)**: `4.2 ms` P99 proxy hop (`16 vCPUs`), best for North-South enterprise governance, Entra ID OAuth2, `azure-openai-token-limit` PTU quota enforcement, and FinOps BU chargeback.
   - **Higress / Envoy AI Gateway (`C++ Envoy + Rust/WASM`)**: **`1.4 ms` P99 proxy hop (`13.14×` faster than Python proxy)** on only **`8 vCPUs`**, native Rust SIMD pre-tokenizer (`0.35 ms`), Bounded-Load Prefix-Tree KV-aware routing, and `<5 ms` circuit-breaking failover.
   - **Kong AI Gateway Enterprise (`Nginx/LuaJIT + Rust Router`)**: `2.6 ms` P99 proxy hop (`14 vCPUs`), turnkey multi-cloud AI plugins & PII redaction.
   - **LiteLLM Proxy (`Python FastAPI/uvloop + Redis`)**: `18.4 ms` P99 proxy hop (`48 vCPUs` at `6,000` concurrent SSE streams), best for rapid developer prototyping and 100+ model SDK unification.
2. **Stateless Round-Robin vs. Bounded-Load Prefix-Tree KV Affinity Routing (`K=8` Replicas)**:
   - Stateless Round-Robin yields **`12.5%`** prefix cache hit rate (`5,632` effective prefill tokens/req, requiring `32` Prefill H200 GPUs).
   - Bounded-Load Prefix-Tree routing (`Load Factor <= 1.25x` + live `vllm:gpu_cache_usage_perc` telemetry) lifts prefix hit rate to **`89.4%`** (`2,482` effective prefill tokens/req, **`-55.93%` prefill compute**, requiring only **`8` Prefill H200 GPUs**).
3. **Entity-Guarded Tenant-Isolated Semantic Cache (`tau = 0.96` vs. Naive `tau = 0.88`)**:
   - Eliminates the **`6.80%` cross-entity/date/ACL hallucination contamination** of naive $\tau = 0.88$ vector caches while safely offloading **`18.5%` (`92.5 QPS`)** at `0.02%` false-positive rate.
4. **3-Scheme End-to-End Fleet & Annual TCO Comparison (`500 QPS` Peak / `320 QPS` Avg)**:
   - **Scheme C (`#684` Dual-Tier `APIM + Higress/Envoy AI` + Pre-Tokenizer `WCU` + Entity-Guarded Cache + Bounded-Load Prefix-Tree)** achieves **`P99 TTFT = 195 ms` (`17.85×` faster than Scheme A)**, **`P99 TPOT = 13.4 ms`**, **`99.7%` SLA Goodput**, and cuts fleet size from **`80× H200` (`$1,449,696/yr`)** to **`32× H200` (`8P + 24D`, `$564,814/yr` — saving `$884,882/yr` vs. Scheme A and `$1,895,186/yr` vs. pure Cloud PTU)**.

## Run

```bash
python experiments/enterprise_ai_gateway_apim_higress_kong_litellm_kv_routing_ptu_failover_sizer/run.py
pytest tests/test_enterprise_ai_gateway_apim_higress_kong_litellm_kv_routing_ptu_failover_sizer.py -q
```
