# Enterprise AI Gateway Architecture (`Azure APIM` vs. `Higress / Envoy AI Gateway` vs. `Kong AI` vs. `LiteLLM`), Prefix-Aware KV Affinity Routing, Pre-Tokenizer `WCU` Admission Control, Entity-Guarded Semantic Cache & `PTU → AKS → PAYGO` Failover Sizer (#684)

> **Target Audience**: **Cloud & AI Solution Architects** designing enterprise-wide GenAI API Gateways, multi-tenant `TPM/PTU` quota governance, hybrid `Cloud PTU + Self-Hosted AKS (vLLM/SGLang) + Serverless PAYGO` failover routing, and GPU fleet sizing.
>
> **Companion Interactive Study Labs & Calculators**:
> - 📱 **[Interactive H5 Study Lab (Dual-Tier Gateway Pipeline + 4-Stack Benchmark + Live Sliders for Semantic Cache, Prefix-Tree KV Routing & GPU Sizer)](../h5/ai-gateway-apim-higress-kong-litellm-kv-routing-sizer-lab.html)**
> - 🧮 **[Interactive HTML Capacity Sizer](../reports/enterprise-ai-gateway-apim-higress-kong-litellm-kv-routing-ptu-failover-sizer.html)**
> - 📊 **[7-Card 4:5 Visual Benchmark Report Deck](../reports/enterprise-ai-gateway-apim-higress-kong-litellm-kv-routing-ptu-failover-sizer-cards.html)**
> - 🧪 **[Reproducible Analytical Python Model & JSON Baseline](../../experiments/enterprise_ai_gateway_apim_higress_kong_litellm_kv_routing_ptu_failover_sizer/run.py)**

---

## ⚡ 3-Minute Executive Takeaways

![Enterprise AI Gateway Architecture & KV-Affinity Routing Sizer Summary](../../assets/svg/enterprise-ai-gateway-apim-higress-kong-litellm-kv-routing-ptu-failover-faq-summary.svg)

1. **Why Stateless L7 Round-Robin (`Nginx / ALB`) Wastes `55.9%` of Downstream `vLLM / SGLang` Prefill Compute**:
   - In an enterprise multi-BU Agent/RAG workload (**`500 QPS` peak**, `320 QPS` average, $L_{\text{in}} = 6,144$ tokens with `4,096` shared system/RAG prefix + `2,048` user query, $L_{\text{out}} = 512$ tokens) across $K=8$ backend `vLLM / SGLang` replicas, stateless HTTP Round-Robin scatters identical prefixes across all 8 replicas. Downstream **Prefix KV Cache hit rate collapses to $1/K = 12.5\%$**, forcing **`5,632` effective prefill tokens/req** (**32 Prefill H200 GPUs**).
   - Switching to **Bounded-Load Prefix-Tree Routing (consistent prefix-block hashing with load factor $\le 1.25\times$ and live `vllm:gpu_cache_usage_perc` scraping)** lifts prefix cache hit rate to **`89.4%`**, slashing effective prefill tokens to **`2,482` tokens/req (`-55.93%` prefill compute)** and cutting the Prefill pool to **8 H200 GPUs**.
2. **4-Stack AI Gateway Data-Plane Benchmark at `6,000` Concurrent SSE Streams (`500 QPS × 12.0 s`)**:
   - Single-tier Python gateways (`LiteLLM Proxy` without C++/Rust data-plane offload) incur **`18.4 ms` P99 hop latency** and require **`48 vCPUs`** at `6,000` concurrent SSE streams (`25,600 chunks/sec`) due to Python JSON/SSE serialization and per-request Redis state sync.
   - **`Higress / Envoy AI Gateway` (C++ Envoy + Rust SIMD WASM)** achieves **`1.4 ms` P99 hop latency (`13.14×` faster)** on just **`8 vCPUs`**, while **`Azure APIM`** (`4.2 ms` P99) excels at North-South Entra ID OAuth2, `azure-openai-token-limit` PTU governance, and FinOps chargeback. Combining **North-South `Azure APIM` + East-West `Higress / Envoy AI Gateway`** delivers the optimal enterprise architecture (`1.6 ms` combined hop overhead).
3. **The Semantic Cache Hallucination Trap: Never Enable Unchecked Global $\tau = 0.88$ Vector Caching**:
   - Naive global semantic caching at cosine threshold $\tau = 0.88$ yields a `34.0%` hit rate but causes a catastrophic **`6.80%` cross-entity/date/ACL hallucination contamination rate** (e.g., serving cached `"Q1 2025 revenue"` answers for `"Q1 2026 revenue"` queries).
   - **`#684` Entity-Guarded Tenant-Isolated Semantic Caching ($\tau = 0.96$ + NER Date/Number/Entity verification)** reduces false-positive contamination to **`0.02%`** while safely offloading **`18.5%` (`92.5 QPS`)** of peak traffic before it ever reaches the GPU cluster.
4. **3-Scheme End-to-End Fleet & Annual TCO Comparison (`500 QPS` Peak / `320 QPS` Avg)**:
   - Compared to Scheme A (`Naive Nginx Round-Robin`, **`80× H200` at `$1,449,696/yr`**) and pure Cloud PTU (**`820 PTUs` at `$2,460,000/yr`**), **Scheme C (`#684` Dual-Tier `APIM + Higress/Envoy` + Pre-Tokenizer `WCU` Token Bucket + $\tau=0.96$ Entity-Guarded Cache + Bounded-Load Prefix-Tree)** cuts **`P99 TTFT` from `3,480 ms` to `195 ms` (`17.85×` faster)**, lowers **`P99 TPOT` to `13.4 ms`**, achieves **`99.7%` SLA Goodput**, and requires only **`32× H200` (`8P + 24D`, `$564,814/yr` — saving `$884,882/yr` vs. Scheme A and `$1,895,186/yr` vs. pure Cloud PTU)**.

---

## 💬 Solution Architect Deep-Dive Q&A

### Q1: How do `Azure APIM`, `Higress / Envoy AI Gateway`, `Kong AI Gateway`, and `LiteLLM Proxy` compare at `500 QPS` (`6,000` concurrent SSE streams)?

| Dimension | **Azure APIM (GenAI Gateway)** | **Higress / Envoy AI Gateway** | **Kong AI Gateway Enterprise** | **LiteLLM Proxy (Python)** |
| :--- | :--- | :--- | :--- | :--- |
| **Data-Plane Runtime** | Managed C# / .NET Proxy | **Envoy C++ Core + Rust/WASM** | Nginx / OpenResty LuaJIT + Rust | Python `FastAPI` + `uvloop` + Redis |
| **P99 Proxy Hop (`6,000` SSE)** | `4.2 ms` | **`1.4 ms` (Lowest)** | `2.6 ms` | `18.4 ms` (Python SSE/Redis bottleneck) |
| **Gateway CPU (`500 QPS`)** | `16 vCPUs` | **`8 vCPUs`** | `14 vCPUs` | `48 vCPUs` |
| **Pre-Tokenizer `TPM` Quota** | ✅ Native (`azure-openai-token-limit`) | ✅ **Rust SIMD Tokenizer (`0.35 ms`)** | ✅ Native Plugin | ✅ `tiktoken` (CPU-intensive) |
| **KV-Aware Prefix-Tree Routing** | ❌ L7 Round-Robin / Weighted / Priority | ✅ **Native Prefix-Tree + Queue Watermark** | ⚠️ Custom Consistent Hash | ❌ No KV Prefix-Tree awareness |
| **Optimal Architectural Role** | **North-South Enterprise Edge**: Entra ID OAuth2, PTU quota governance, BU FinOps chargeback | **East-West Inference Ingress**: KV-affinity routing & `<5 ms` failover in front of AKS `vLLM/SGLang` | Multi-cloud enterprise API standardization, PII redaction & plugin suite | Rapid developer prototyping, 100+ model SDK unification & internal sandbox |

---

### Q2: How do we hand-calculate `Input TPM`, `Output TPM`, Weighted `PTU WCU/min`, and Pre-Tokenizer Admission Control?

1. **Concurrent SSE Connections (Little's Law at the L7 Gateway)**:
   $$\text{Concurrent SSE Streams} = \text{QPS}_{\text{peak}} \times \overline{T_{\text{stream}}} = 500 \times 12.0\text{ s} = 6,000\text{ active streams}$$
2. **Cluster `Input TPM`, `Output TPM`, and Weighted `PTU WCU/min`**:
   - Because Decode tokens are memory-bandwidth bound, cloud PTU/GSU meters weight **1 Output Token = $4\times$ Input Tokens**:
     $$\text{Input TPM}_{\text{peak}} = 500 \times 6,144 \times 60 = 184.32\text{M Tokens/min}$$
     $$\text{Output TPM}_{\text{peak}} = 500 \times 512 \times 60 = 15.36\text{M Tokens/min}$$
     $$\text{Weighted WCU TPM}_{\text{peak}} = 184.32\text{M} + 4 \times 15.36\text{M} = 245.76\text{M WCU/min}$$
   - Provisioning pure Cloud PTUs for `500 QPS` peak (at `300,000 WCU/min` per PTU, `$250/PTU/month`) requires **`820 PTUs` (`$2,460,000/yr`)**.
3. **Pre-Tokenizer WCU Reservation vs. Post-Call Accounting**:
   - Post-call accounting only deducts tokens *after* the `12 s` SSE stream completes, letting `64+` burst `32K` requests flood the GPU pool simultaneously and triggering a **`3.40×` HTTP 429 retry storm**.
   - Pre-flight Rust SIMD tokenization computes $L_{\text{in}}$ in **`0.35 ms`**, reserves $\text{WCU}_{\text{reserve}} = L_{\text{in}} + 4 \cdot \hat{L}_{\text{out,P90}}$ upfront, and reconciles exact output tokens upon `[DONE]` (`1.00×` retry amplification).

---

### Q3: How does Bounded-Load Prefix-Tree Routing avoid both Round-Robin Cache Thrashing and Sticky-Hash Hotspots?

- **Stateless Round-Robin ($K=8$)**: `12.5%` prefix hit rate (`5,632` effective prefill tokens/req, `32` Prefill H200 GPUs).
- **Unbounded Sticky Prefix Hash**: `93.0%` prefix hit rate, but a single viral agent workflow skews queue depth to **`2.85×`** average, blowing up `P99 TTFT`.
- **`#684` Bounded-Load Prefix-Tree + Live KV Telemetry**: Hashes `256-token` prefix chunks into a radix index while scraping `vllm:gpu_cache_usage_perc` and active queue depth every `200 ms`. Routes to the prefix-owning replica if load $\le 1.25\times \overline{Q}$ and KV occupancy $< 88\%$, otherwise spills to the secondary replica. Achieves **`89.4%` prefix hit rate** (`2,482` effective prefill tokens/req, **`-55.93%` prefill compute**) with `1.18×` bounded queue balance (**8 Prefill H200 GPUs**).

---

## 📊 3-Scheme End-to-End Fleet & Annual TCO Decision Matrix

| Metric | **Scheme A: Naive Nginx Round-Robin + Post-Call Quota** | **Scheme B: Single-Tier Python Proxy + Unchecked Cache ($\tau=0.88$)** | **🏆 Scheme C: `#684` Dual-Tier `APIM + Higress` + Guarded Cache + Prefix-Tree** |
| :--- | :---: | :---: | :---: |
| **Gateway Stack & CPU (`6,000` SSE)** | Nginx L7 (`3.1 ms` / `12 vCPUs`) | LiteLLM Python (`18.4 ms` / `48 vCPUs`) | **Azure APIM + Higress/Envoy (`1.6 ms` / `8 vCPUs`)** |
| **Semantic Cache Hit / FP Contamination** | `0.0%` / `0.00%` | `34.0%` / **`6.80%` (Compliance Failure)** | **`18.5%` / `0.02%` (`92.5 QPS` safely offloaded)** |
| **Downstream Prefix KV Hit Rate** | `12.5%` (`5,632 tok/req`) | `42.0%` (`4,424 tok/req`) | **`89.4%` (`2,482 tok/req`, `-55.9%` prefill)** |
| **Burst 429 Retry Amplification** | `3.40×` | `1.35×` | **`1.00×` (Pre-Tokenizer WCU Reservation)** |
| **End-to-End `P99 TTFT` / `P99 TPOT`** | `3,480 ms` / `34.2 ms` | `620 ms` / `19.6 ms` | **`195 ms` (`17.85×` faster) / `13.4 ms` (`2.55×` lower)** |
| **SLA Goodput** | `52.4%` | `86.2%` | **`99.7%` (`+47.3 pts`)** |
| **Total H200 GPUs (`Prefill + Decode`)** | **`80× H200`** (`32P + 48D`) | **`48× H200`** (`16P + 32D`) | **`32× H200` (`8P + 24D`, `-60.0%` GPUs)** |
| **Annual Total TCO (`USD / yr`)** | **`$1,449,696 / yr`** | **`$860,522 / yr`** | **`$564,814 / yr` (Saves `$884,882 / yr`)** |

---

## ✅ Production Sign-Off Checklist

- [ ] **Dual-Tier Gateway Split**: Deploy `Azure APIM` (or `Kong Enterprise`) at the North-South enterprise edge for Entra ID OAuth2, PTU quota governance, and BU chargeback, paired with `Higress / Envoy AI Gateway` (Rust/C++) as the East-West inference ingress (`< 2 ms` P99 hop at `6,000+` SSE streams).
- [ ] **Pre-Tokenizer `WCU` Admission & `<5 ms` Circuit Breaker**: Reserve $\text{WCU} = L_{\text{in}} + 4 \cdot \hat{L}_{\text{out}}$ before forwarding using a Rust SIMD tokenizer (`0.35 ms`) and configure instant failover (`Tier-1 PTU / H200` $\rightarrow$ `Tier-2 Overflow` $\rightarrow$ `Tier-3 Cross-Region PAYGO`) upon `429 Retry-After` or `KV > 88%`.
- [ ] **Bounded-Load Prefix-Tree Routing**: Replace Round-Robin with 256-token block prefix-tree routing bounded at $\le 1.25\times$ average queue depth to maintain $\ge 85\%$ prefix cache hit rate without hot-spot queueing.
- [ ] **Entity-Guarded Semantic Cache ($\tau \ge 0.96$)**: Partition vector caches strictly by `(Tenant_ID, ACL_Hash, Model_ID, System_Prompt_Hash)` and enforce regex/NER date, number, and entity verification (`< 0.05%` false-positive rate).
