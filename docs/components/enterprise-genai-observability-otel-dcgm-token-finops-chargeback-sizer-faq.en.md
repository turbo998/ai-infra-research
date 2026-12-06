# Enterprise GenAI Observability (`OpenTelemetry GenAI + DCGM`), Weighted Token FinOps Chargeback & Nighttime Tidal `LLM-as-a-Judge` Sizer Guide (#814)

> **Language / 语言**: [简体中文](./enterprise-genai-observability-otel-dcgm-token-finops-chargeback-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/genai-observability-otel-dcgm-token-finops-chargeback-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-genai-observability-otel-dcgm-token-finops-chargeback-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-genai-observability-otel-dcgm-token-finops-chargeback-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_genai_observability_otel_dcgm_token_finops_chargeback_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise GenAI Observability OTel + DCGM, Weighted Token FinOps & Nighttime LLM-as-a-Judge Sizer Summary](../../assets/svg/enterprise-genai-observability-otel-dcgm-token-finops-chargeback-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | Option A: Unmetered Shared Pool (`No Chargeback` · `31.5%` Shadow Token Waste) | Option B: 100% Full-Payload Commercial SaaS APM + Daytime `100%` `70B LLM-as-a-Judge` | Option C: Infrastructure Metrics Only (`No Token-Level OTel`) | Option D: **`OTel GenAI + ClickHouse` Tail-Sampling + Weighted Token FinOps Circuit Breaker + Nighttime Tidal `8.2%` `LLM-as-a-Judge`** ✅ |
|---|---|---|---|---|
| **Target Platform (`304× H200` · `2,000 QPS`)** | `60B tokens/month` across `45` business units with no per-tenant quota or loop breaker | Same (`6.0 TB/day` of raw prompt/response JSON shipped to commercial SaaS APM) | Same (tracks GPU temp/util, but blind to runaway agent loops and prefix-cache busting) | Same (`100%` structured token/latency metrics + `8.2%` tail/stratified payload capture in Zstd `ClickHouse`) |
| **3-Yr Observability & APM Storage Bill** | `$0.18M` | **`$1.95M` ❌** (`6.0 TB/day` commercial APM ingestion) | `$0.24M` | **`$0.23M` ✅ (`12.4×` Zstd columnar `ClickHouse` + tail sampling saves `$1.72M / -88.2%`!)** |
| **Online `LLM-as-a-Judge` GPU Cost** | `$0` (blind to hallucinations) | **`30× H200` (`$2.36M` ❌ · runs `100%` daytime synchronous `70B` judge)** | `$0` (blind) | **`$0` Dedicated GPUs ✅ (`8.2%` stratified + low-logprob samples evaluated at night on idle inference GPUs `#793`, saving `$2.36M`!)** |
| **Unproductive Shadow Token Waste (`%`)** | **`31.5%` Waste ❌** (`96× H200` = **`$7.56M`** burned on runaway agent loops & uncached prefixes!) | `18.0%` Waste (`55× H200` = `$4.33M`) | `28.0%` Waste (`85× H200`) | **Cut to `3.2%` ✅ (weighted chargeback + `15`-step loop breaker reclaims `86× H200` = `$6.77M`!)** |
| **Active Production Fleet Required** | `304× H200` | `334× H200` (`304` + `30` judge GPUs) | `296× H200` | **`218× H200` ✅ (Eliminates `86–116` redundant H200 GPUs!)** |
| **3-Year Total Governance + Waste Ledger** | **`$7.74M` loss** ❌ | **`$8.65M` cost** ❌ | **`$6.86M` loss** | **`$0.99M` ✅ (`$0.23M` ClickHouse + `$0.76M` residual · Saves `$6.75M–$7.66M` over 3 years!)** |

---

## 2. Core Architectural Deep Dive: The 4-Factor Weighted Token Chargeback Formula & Nighttime Tidal `LLM-as-a-Judge`

### Q1: How does the 4-Factor Weighted Token Chargeback Formula eliminate `28.3%` of cluster GPU waste (`86× H200`)?
Charging flat per-token rates fails to penalize **Prefix Cache Busting** (placing dynamic timestamps at the start of a `32K` system prompt) or **Runaway Agent Loops**. Enforcing:
$$\text{Billable\_Units} = 1.0 \cdot T_{\text{in, uncached}} + 0.20 \cdot T_{\text{in, cached}} + 4.0 \cdot \left(T_{\text{think}} + T_{\text{answer}}\right)$$
rewards business units with an **`80%` discount for aligning shared prefixes** while charging `4×` for bandwidth-bound Decode tokens, and trips an automated circuit breaker when any single request exceeds `15` agent steps or `$0.45` — reclaiming **`86× H200` (`$6.77M`)**.

### Q2: How do Tail-Sampled `ClickHouse` Spans and Nighttime Tidal `LLM-as-a-Judge` save an additional `$4.08M`?
1. **100% Metrics + `8.2%` Tail-Sampled Payloads in `ClickHouse` (`$1.95M ➔ $0.23M`)**: Records `240-byte` numeric `OpenTelemetry GenAI` spans for `100%` of requests while storing full prompt/response bodies only for errors, `>P95` slow requests, user thumbs-down, low-logprob outputs, and a `5%` random baseline (`8.2%` total).
2. **Zero-CapEx Nighttime `70B LLM-as-a-Judge` (`$2.36M ➔ $0`)**: Evaluates that `8.2%` sample asynchronously between `21:00–07:00` using idle daytime inference GPUs reclaimed via `K8s Kueue` (`#793`).

---

## 3. Quantitative Decision Matrix (`304× H200` Baseline Fleet · `2,000 QPS` · `45` Business Units)

| Metric | Option A: Unmetered Pool | Option B: Commercial APM + Sync Judge | Option C: Infra Metrics Only | Option D: **`OTel + ClickHouse` + Weighted FinOps + Night Judge** ✅ |
|---|---|---|---|---|
| **3-Yr APM & Span Storage Cost** | `$0.18M` | `$1.95M` ❌ | `$0.24M` | **`$0.23M` ✅ (`-88.2%` vs. SaaS APM)** |
| **Dedicated `LLM-as-a-Judge` GPUs** | `0` (blind) | `30× H200` (`$2.36M` ❌) | `0` (blind) | **`0` Dedicated GPUs ✅ (`$0` nighttime tidal reuse)** |
| **Shadow Token Waste (`%` / GPUs)** | `31.5%` (`96× H200` = `$7.56M` ❌) | `18.0%` (`55× H200` = `$4.33M`) | `28.0%` (`85× H200`) | **`3.2%` ✅ (`9.6` GPUs = `$0.76M` · Reclaims `86× H200`!)** |
| **Required Production Fleet** | `304× H200` | `334× H200` | `296× H200` | **`218× H200` ✅** |
| **3-Yr Total Governance + Waste Cost** | **`$7.74M`** ❌ | **`$8.65M`** ❌ | **`$6.86M`** | **`$0.99M` ✅ (Saves `$6.75M–$7.66M`!)** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Emit Standardized `OpenTelemetry GenAI` Attributes on 100% of Requests**: Track `tenant_id`, `uncached_input_tokens`, `cached_input_tokens`, `thinking_tokens`, `ttft_ms`, and `tpot_ms`.
- [ ] **2. Enforce Weighted Chargeback (`0.2×` Cached Input, `1.0×` Uncached Input, `4.0×` Output) & `15`-Step Loop Circuit Breakers**: Eliminate the `31.5%` shadow token waste.
- [ ] **3. Run `LLM-as-a-Judge` Asynchronously on `8.2%` Stratified/Low-Confidence Samples Using Nighttime Idle GPUs**: Save `30× H200` (`$2.36M`) in daytime judge capacity.
