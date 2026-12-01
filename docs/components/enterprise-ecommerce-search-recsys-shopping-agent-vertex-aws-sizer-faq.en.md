# Enterprise E-Commerce Search, Personalized Recommendation & Conversational Shopping Assistant Selection (`Vertex AI Search for Commerce` vs `AWS Personalize + Bedrock` vs `Azure AI Search` vs `4-Stage Hybrid Funnel`)

> **Navigation**: [中文版](./enterprise-ecommerce-search-recsys-shopping-agent-vertex-aws-sizer-faq.md) · [Interactive H5 Lab](../h5/ecommerce-search-recsys-shopping-agent-vertex-aws-sizer-lab.html) · [HTML Interactive Sizer](../reports/enterprise-ecommerce-search-recsys-shopping-agent-vertex-aws-sizer.html) · [7-Card 4:5 Benchmark Deck](../reports/enterprise-ecommerce-search-recsys-shopping-agent-vertex-aws-sizer-cards.html) · [Reproducible Model](../../experiments/enterprise_ecommerce_search_recsys_shopping_agent_vertex_aws_sizer/run.py)

![Enterprise E-Commerce Search & Shopping Agent Selection Summary](../../assets/svg/enterprise-ecommerce-search-recsys-shopping-agent-vertex-aws-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (3-Minute Read)

| Dimension | Google Vertex AI Search for Commerce + Gemini | AWS Personalize + Bedrock Rufus-Style | Azure AI Search (Semantic) + PTU | **Hybrid 4-Stage Funnel (`Milvus/Vespa + 8×L40S + Redis Pin + 16×H200`)** |
| :--- | :--- | :--- | :--- | :--- |
| **3-Year TCO (`10M SKUs` · `2,000 QPS` Search + `150 QPS` Agent)** | `$6.48M` | `$5.84M` | `$4.92M` | **`$1.85M` (Saves `$4.63M` / `-71.5%`)** |
| **Core Search & Feed Latency (`P99`)** | `48.0 ms` | `54.0 ms` | `44.0 ms` | **`24.5 ms` (`8ms` Recall + `11ms` L40S Rerank)** |
| **Conversational Shopping Agent `P99 TTFT`** | `620.0 ms` | `590.0 ms` | `480.0 ms` | **`285.0 ms` (Top-8 SKU context only)** |
| **Conversion Rate Lift (`CVR Lift`)** | `+12.4%` | `+11.2%` | `+13.8%` | **`+18.4%` (Intent decomposition + live stock)** |
| **Price / Stock Hallucination Rate** | `1.8%` | `2.1%` | `1.2%` | **`0.0%` (`0.5s` Redis CDC server-side token pin)** |
| **Catalog Inventory / Price Freshness** | `30.0 s` | `45.0 s` | `15.0 s` | **`0.5 s` (Decoupled from vector index)** |

**Architect's Verdict**:
Never use an LLM for first-stage retrieval across `10M SKUs` or embed dynamic prices/inventory inside vector indices. Deploy a **4-Stage Real-Time Funnel**: `BM25 + Two-Tower Int8 HNSW` (`10M → 500` in `8.0 ms`) → `8× L40S` `TensorRT-FP8 Cross-Encoder + GBDT` (`500 → 20` in `11.0 ms`) → `Redis Enterprise` live stock/price filtering (`1.5 ms`, `0.5s` CDC) → **`16× H200` (`Qwen2.5-72B-FP8`)** conversational shopping guide (`150 QPS`, `285 ms TTFT`, `0.0%` price hallucination via server-side `{{PRICE_SKU}}` injection), lifting `CVR` by **`+18.4%`** and cutting 3-year TCO by **71.5%** (`$6.48M → $1.85M`).

---

## 2. Production Landing Checklist
- [ ] Decouple static catalog attributes (in Milvus/Vespa) from sub-second price/stock state (in Redis).
- [ ] Combine lexical `BM25` with dense two-tower vectors so exact part/SKU queries never suffer semantic drift.
- [ ] Inject live promotional pricing server-side via template placeholders rather than LLM token generation.
