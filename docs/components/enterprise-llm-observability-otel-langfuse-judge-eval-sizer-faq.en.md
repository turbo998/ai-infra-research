# Enterprise LLM Observability, OpenTelemetry GenAI & Automated Judge Evaluation Sizing Guide: `LangSmith / Arize Phoenix / Langfuse` vs. `Async OTel + ClickHouse ZSTD-12.4× + 2×L40S Online Screener + Off-Peak Idle H200 Judge`

> **Language / 语言**: [简体中文](./enterprise-llm-observability-otel-langfuse-judge-eval-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/llm-observability-otel-langfuse-judge-eval-lab.html) · [🧮 HTML Interactive Sizer](../reports/enterprise-llm-observability-otel-langfuse-judge-eval-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-llm-observability-otel-langfuse-judge-eval-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_llm_observability_otel_langfuse_judge_eval_sizer/README.md)

![Enterprise LLM Observability & Judge Evaluation Summary](../../assets/svg/enterprise-llm-observability-otel-langfuse-judge-eval-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Read)

| Dimension | Option A: Commercial SaaS Trace Billing (`$0.50/1K Traces`) + `100%` Daytime Online `70B LLM-as-a-Judge` | Option B: Self-Hosted Row-Store Postgres + `20%` Random Online `70B Judge` | Option C (Recommended): Async `OpenTelemetry GenAI` + `Langfuse v3 / Phoenix (ClickHouse ZSTD-12.4×)` + `2× L40S` 100% Screener + **Nighttime Idle H200 `5%` Stratified Judge** |
| :--- | :--- | :--- | :--- |
| **Target Scenario** | `<50,000` requests/day startups without on-prem data residency constraints | Small internal pilots (`<50 QPS`) before trace storage and judge GPU costs explode | **Enterprise production AI gateway (`1,000 QPS` · `2.59B` traces/mo · `20.7 TB/mo` raw telemetry)** |
| **Added Request Tail Latency (`ΔP99 TTFT`)** | **`+18.5 ms`** (synchronous/semi-sync HTTP SDK trace exports block worker event loops) | `+6.2 ms` (Postgres connection pool contention under JSONB burst inserts) | **`+0.15 ms` (`-99.2%` via lock-free ring-buffer export to local DaemonSet `OTel Collector`)** |
| **Monthly Storage Footprint (`20.7 TB` Raw)** | Cloud-hosted (expensive per-GB retention overages + prompt data leaves enterprise VPC) | `20.7 TB/mo` (uncompressed row-store + B-tree bloat) | **`1.67 TB/mo` (`ClickHouse` columnar storage + `12.4× ZSTD` dictionary compression on repeated system prompts)** |
| **Quality Defect / Hallucination Recall** | `99.2%` (burns **`32× H200`** dedicated GPUs running daytime 70B Judge!) | **`20.0%`** (uniform random sampling misses `80%` of tail hallucinations) | **`98.6%` (`2× L40S` `6.5ms` `ModernBERT` 100% screen + `5%` anomaly queue evaluated on nighttime idle `H200`s)** |
| **Dedicated Judge GPUs & 3-Year TCO** | **`32× H200` Judge GPUs** · **`$6.41M` 3-Yr TCO** (`$3.89M` SaaS + `$2.52M` Judge GPUs) | **`8× H200` Judge GPUs** · **`$1.48M` 3-Yr TCO** | **`2× L40S + 0× Dedicated H200` · `$0.46M` 3-Yr TCO (`$5.95M / -92.8%` saved vs. Option A)** |

> **Architect's Takeaway**: At `1,000 QPS` (`2.59B` traces/month), enterprise observability faces two massive cost traps: **(1) Per-trace SaaS billing (`$0.50/1K` traces = `$3.89M` over 3 years)** and **(2) Running a `70B` LLM-as-a-Judge online on 100% of traffic (`32× H200` = `$2.52M` over 3 years)**. The optimal architecture uses a **3-Layer Observability & Evaluation Funnel**: **(1) Async `OpenTelemetry GenAI` + `ClickHouse` Columnar Storage (`Langfuse v3 / Phoenix`)** compressing `20.7 TB/mo` raw JSON by **`12.4×` to `1.67 TB/mo`** with `+0.15ms` gateway overhead; **(2) `2× L40S` 100% Online Screener (`ModernBERT-Large / Halugate` in `6.5ms`)** scoring faithfulness and entropy on every response; and **(3) `5%` Stratified Anomaly Queue on Nighttime Idle `H200`s (`0` dedicated H200s)** running deep `70B/671B` root-cause evaluation during `00:00–06:00` off-peak hours, capturing **`98.6%` of production quality defects** while cutting 3-year TCO by **`-92.8%` (`$6.41M → $0.46M`)**.

---

## 2. Quantitative Sizing Formulas (`1,000 QPS` · `2.59B` Traces/Month)

1. **`ClickHouse` Columnar Dictionary + `ZSTD` Compression (`12.4×`)**:
   Because `85–90%` of prompt prefixes (`system_prompt`, tool schemas, RAG templates) repeat across requests within the same 8,192-row granule, `ClickHouse` `ZSTD(3)` shrinks `20.74 TB/mo` raw telemetry to **`1.67 TB/mo`** (`$4,200/mo` hot NVMe + warm S3 Parquet).
2. **Tier-1 100% Online Hallucination Screener (`2× L40S`)**:
   At `620 QPS/GPU` (`6.5ms` latency) for `ModernBERT-Large` entailment scoring and $\rho = 0.80$ utilization:
   $$N_{\text{L40S}} = \left\lceil \frac{1,000}{620 \times 0.80} \right\rceil = \mathbf{2\times\text{L40S}}$$
3. **Tier-2 `5%` Stratified Nighttime `70B/671B` Judge (`0×` Dedicated `H200`s)**:
   Routing the `5%` lowest-faithfulness / highest-entropy traces (`4.32M` traces/day) into a Kafka batch queue processed during the 6-hour nighttime window (`200 traces/s` over `00:00–06:00`) reuses `16× H200` released by KEDA diurnal scale-in (`#764`), requiring **`0` dedicated Judge H200s**.

---

## 3. Platform Selection Matrix & Checklist

| Platform / Stack | Storage Engine & Compression | Open-Source / Self-Host | `1,000 QPS` Write Scale | 3-Year Total TCO | Recommended Use Case |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. `LangSmith` SaaS + 100% Online 70B Judge** | Managed Cloud | Proprietary SaaS | High | `$6.41M` | `<5M` traces/mo teams deeply tied to LangChain |
| **2. `Arize Phoenix` (Open-Source OTel)** | `OpenInference` OTel | Apache-2.0 | High (with OLAP) | `$0.54M` | Embedding drift analysis & RAG experimentation workbench |
| **3. `Langfuse v3` on `ClickHouse` + Tidal Judge** | **Columnar `ClickHouse` (`12.4× ZSTD`) + S3** | **MIT Core** | **Very High (`>5K spans/s`)** | **`$0.46M` (`-92.8%`)** | **Production enterprise gateway tracing, FinOps chargeback & eval loop** |
| **4. Legacy Full-Text APM (`Datadog / ELK`)** | Inverted index (`2.5×` bloat) | Commercial / Heavy ES | High | `$2.95M` | Infrastructure metrics only; never index full LLM prompts in ES |

- **Pre-Production Checklist**:
  - [ ] Standardize on CNCF `OpenTelemetry GenAI` attributes (`gen_ai.usage.*`, `gen_ai.server.time_to_first_token`, `gen_ai.server.time_per_output_token`).
  - [ ] Use **Binary Atomic Rubrics (`yes/no` JSON schema)** and **Swap-Position De-biasing** in offline `70B Judge` prompts to raise human agreement ($\kappa = 0.89$).
  - [ ] Automatically promote low-faithfulness / thumbs-down traces into the CI/CD Golden Regression Dataset.
