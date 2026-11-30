# Enterprise Hybrid-Cloud Bursting & Prefix-Affinity AI Gateway Architecture Selection & Capacity Sizing Guide (`#671`)

> **Language / 语言**: [简体中文](./enterprise-hybrid-cloud-bursting-prefix-affinity-gateway-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/hybrid-cloud-bursting-prefix-affinity-gateway-sizer-lab.html) · [🧮 HTML Capacity Sizer](../reports/enterprise-hybrid-cloud-bursting-prefix-affinity-gateway-sizer.html) · [🃏 7-Card 4:5 Benchmark Report](../reports/enterprise-hybrid-cloud-bursting-prefix-affinity-gateway-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_hybrid_cloud_bursting_prefix_affinity_gateway_sizer/run.py)

![Enterprise Hybrid-Cloud Bursting & Prefix-Affinity AI Gateway Summary](../../assets/svg/enterprise-hybrid-cloud-bursting-prefix-affinity-gateway-faq-summary.svg)

---

## Executive Summary Card (3-Minute Read)

| Dimension | Option A: 100% On-Prem Peak Static (`Round-Robin` Gateway) | Option B: 100% Cloud PTU Reserved for Peak (`1,720 PTUs`) | Option C: Base `48× H200` + Reactive `HTTP 429` Retry Spillover to PAYGO | ✅ Option D: 3-Tier Hybrid (`32× H200` Prefix-Affinity Base + `300 PTU` Cushion + Proactive Little's Law PAYGO Burst) |
|---|---|---|---|---|
| **GPU / Cloud Footprint** | `96× H200` (12 static 8-GPU nodes) | `0 GPUs` + `1,720 PTUs` (reserved 24/7 for `135 QPS`) | `48× H200` + Serverless PAYGO | **`32× H200` (4 nodes) + `300 PTUs` + Multi-Cloud PAYGO** |
| **Gateway Routing & Burst Policy** | Stateless Round-Robin (No Prefix Affinity) | Managed Cloud Single-Pool Endpoint | Round-Robin + Reactive `HTTP 429` / `2.5s` Timeout Retry | **Bounded-Load Consistent-Hash Prefix Affinity + Proactive Little's Law Gate (`< 2 ms`)** |
| **Local Prefix Cache Hit Rate** | `18.0%` (shared prefixes scattered across 12 pods) | `55.0%` | `18.0%` | **`78.5%` (lifts per-node throughput from `8.0` to `14.0 QPS`, `1.75×`)** |
| **24-Hour Base Utilization** | `34.3%` (**`65.7%` idle GPU waste**) | `34.3%` (`$2.03M/yr` burned on idle PTUs) | `61.5%` | **`82.6%` (optimal diurnal base-load utilization)** |
| **24h PAYGO Spillover Share** | `0.0%` | `0.0%` | `28.4%` (premature spill due to low cache hit rate) | **`7.8%` (`40.7%` of instantaneous peak QPS, but only `7.8%` of daily tokens!)** |
| **P99 TTFT / `HTTP 429` Rate** | `640 ms` / `0.0%` | `540 ms` / `0.0%` | `2,180 ms` ❌ / `14.2%` ❌ (`+1,420ms` timeout penalty) | **`490 ms` ✅ / `0.0%` ✅ (`4.45×` faster than reactive spillover)** |
| **Annual TCO** | `$1,589,760 / yr` | `$3,096,000 / yr` | `$1,142,000 / yr` | **`$748,200 / yr` (`-52.9%` / `$841.6K/yr` saved vs. On-Prem Peak, `-75.8%` vs. PTU Peak)** |

> **Architect's Takeaway**: Enterprise LLM workloads exhibit a **`2.5×–3.5×` diurnal and campaign Peak-to-Average ratio**. Sizing 100% of peak capacity on static on-premises GPUs or 100% Cloud Provisioned Throughput (PTU) leaves **over 65% of capital idle during off-peak hours**. Conversely, pairing a smaller on-prem base with naive Round-Robin routing and reactive `HTTP 429` timeout spillover destroys local Prefix Cache hit rates (`18.0%`) and inflates **`P99 TTFT` to `2,180 ms`**. Combining **Bounded-Load Consistent-Hash Prefix Affinity (`78.5%` hit rate, `1.75×` QPS/node)** with **Proactive Little's Law Token-Bucket Spillover (`< 2 ms` pre-dispatch)** and **3-Tier Capacity Slicing (`32× H200` Base + `300 PTUs` + `7.8%` PAYGO Burst)** cuts the base GPU fleet from `96` to **`32× H200` (`-66.7%`)** and slashes annual TCO by **`52.9%` (`$841,560/yr` saved)** with zero `HTTP 429` errors.

---

## 1. Enterprise Workload & Diurnal Traffic Profile

An enterprise operates a customer support and internal copilot platform on **`Llama-3.3-70B-Instruct` (`FP8` weights & KV cache)** with **`I = 12,000` input tokens** (`75%` shared system/RAG prefix = `9,000` tokens) and **`O = 800` output tokens**.

- **Off-Peak (`10 hrs/day`)**: `18.0 QPS` (`13.82M TPM`)
- **Business Hours (`11 hrs/day`)**: `48.0 QPS` (`36.86M TPM`)
- **Campaign / Flash-Sale Peak (`3 hrs/day`)**: **`135.0 QPS` (`103.68M TPM`)**
- **24-Hour Weighted Average Load**:
  $$\overline{\text{QPS}}_{24\text{h}} = \frac{10 \times 18 + 11 \times 48 + 3 \times 135}{24} = \mathbf{46.375\text{ QPS}} \quad (\text{Peak-to-Average} = \mathbf{2.91\times})$$
- **Target Production SLA**: `P99 TTFT ≤ 800 ms`, `P99 TPOT ≤ 22 ms`, `0.0%` client-visible `HTTP 429` errors, and mandatory **in-gateway PII redaction** before any cloud spillover.

---

## 2. Core Architectural Trade-Offs & Formulas

### 2.1 Why Stateless Round-Robin Destroys Local Prefix Cache Hit Rates (`18.0%` vs. `78.5%`)

Under Stateless Round-Robin across $N$ independent inference pods, requests sharing the same `9,000`-token system/knowledge-base prefix are scattered uniformly across pods, causing constant LRU cache thrashing (`r_hit = 18.0%`, effective prefill length $I_{\text{eff}} = 12,000 \times 0.82 = 9,840\text{ tokens}$, yielding only `8.0–8.67 QPS` per `8× H200` node).

With **Bounded-Load Consistent Hashing (`Hash(first 512 tokens)` with load cap factor $c = 1.25$)**:
- Requests sharing a prefix deterministically land on the same primary replica unless its active concurrency exceeds $1.25 \times \overline{L}$;
- Local HBM Prefix Cache hit rate rises to **`78.5%`**, shrinking effective prefill compute per request by **`3.81×`**:
  $$I_{\text{eff, Affinity}} = 12,000 \times (1 - 0.785) = \mathbf{2,580\text{ tokens}}$$
- Sustainable throughput per `8× H200` node jumps from `8.0 QPS` to **`14.0 QPS` (`1.75×` speedup)**, allowing **`4` nodes (`32× H200`)** to serve **`56.0 QPS`** continuously.

### 2.2 Proactive Little's Law Spillover vs. Reactive `HTTP 429` Timeout Fallback

Instead of waiting for local pods to return `HTTP 429` or time out after `2.5s` (`+1,420 ms` tail TTFT penalty in Option C), the AI Gateway tracks each pod's real-time Little's Law active concurrency $L_{\text{active}, k}$ and prefill token queue $Q_{\text{prefill}, k}$:
$$\text{Spillover Trigger:}\quad L_{\text{active}, k} \ge 0.85 \times B_{\text{SLA}} \quad \lor \quad Q_{\text{prefill}, k} > 16,384\text{ tokens}$$
When triggered, the gateway executes **`< 2 ms` streaming PII redaction** and routes the request directly to Tier 2 (`300 PTUs`, `56 → 80 QPS`) or Tier 3 (`Serverless PAYGO`, `80 → 135 QPS`), achieving **`P99 TTFT = 490 ms`** (`4.45×` faster than Option C) and **`0.0%` `HTTP 429` retries**.

### 2.3 The 24-Hour Energy Integral Insight (`40.7%` of Peak QPS = Only `7.8%` of Daily Tokens)

Although Tier 3 Serverless PAYGO handles `55 QPS` out of `135 QPS` (`40.7%`) during the 3-hour spike, integrating over the 24-hour traffic curve reveals:
- **Tier 1 (`32× H200` Self-Hosted Base, `0–56 QPS`)**: Serves **`79.4%`** of total daily tokens at **`82.6%`** average GPU utilization (`$530,000/yr`);
- **Tier 2 (`300 PTUs` Warm Cloud Cushion, `56–80 QPS`)**: Serves **`12.8%`** of total daily tokens (`$126,000/yr`);
- **Tier 3 (`Serverless PAYGO Burst`, `80–135 QPS`)**: Serves only **`7.8%`** of total daily tokens (`$92,200/yr`)!
- **Total Annual TCO**: **`$748,200/yr`** (`$0.511 / 1K requests`), saving **`$841,560/yr` (`-52.9%`)** vs. Option A and **`$2,347,800/yr` (`-75.8%`)** vs. Option B.

---

## 3. Pre-Production Checklist

- [ ] **Configure Bounded-Load Consistent Hashing on Prompt Prefixes (`c = 1.25`)** in the AI Gateway (`Envoy AI Gateway` / `vLLM Router` / `SGLang Router`) to maintain `≥ 70%` local KV cache hit rates.
- [ ] **Replace Reactive `HTTP 429` Timeout Retries with Proactive Little's Law Pre-Dispatch (`0.85 × B_SLA`)** so overflow requests bypass saturated local queues in `< 2 ms`.
- [ ] **Enforce In-Gateway PII Redaction & Token Vault Re-Hydration** before dispatching any burst traffic to external Cloud PTU or Serverless PAYGO endpoints.
