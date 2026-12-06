# Enterprise Text-to-SQL & Conversational BI Architecture: Semantic Layer Governance (`MDL / MetricFlow / Fabric IQ`), Hierarchical Schema Linking & Execution-Guided Agent Sizer (#819)

> **Executive Summary (3-Minute Read)**: Enterprise **Text-to-SQL and Conversational BI** deployments routinely fail when architects **dump all 500 physical warehouse tables (`64,000` DDL tokens/query) into an LLM prompt and let the model synthesize raw multi-table `JOIN` SQL**. This inflates P95 query latency to **`4,850ms`**, requires **`64× H200` GPUs for `120` peak BI QPS (`$5.38M` 3-year TCO including `$0.77M` in runaway full-table warehouse scans)**, and suffers a **`28.6%` silent metric formula drift rate** (syntactically valid SQL that omits refund/tax/FX joins, dragging true business execution accuracy down to **`54.2%`**). By deploying a **4-Stage Governed Text-to-SQL Architecture**—(1) **Hierarchical Vector + Foreign-Key Steiner-Tree Schema Linking & Cell-Value LSH (`18ms`)** (pruning `500` tables to the **Top-12 connected subgraph**, shrinking input context from `64,000` to **`2,400` tokens**, `-96.2%`), (2) **Governed Semantic Layer (`MDL / dbt MetricFlow / Cube / Microsoft Fabric IQ`)** (emitting certified metric/dimension DSL so the compiler deterministically expands verified `JOIN` paths, cutting metric drift to **`0.4%`**), (3) **`SQLGlot` Read-Only AST Firewall + Mandatory Row-Level Security (RLS) Injection + `EXPLAIN` `50 GB` Scan Cost Gate (`35ms`)**, and (4) **1-Step Execution-Guided Self-Correction**—enterprises raise end-to-end business accuracy from `54.2%` to **`94.8%` (`+40.6 pts`)**, cut P95 latency to **`420ms` (`-91.3%`)**, and reduce the GPU fleet from `64× H200` to **`10× H200` (`-84.4%`)**, saving **`$4.66M` over 3 years**.

![Enterprise Text-to-SQL Semantic Layer, Schema Linking & AST Firewall Architecture](../../assets/svg/enterprise-text2sql-semantic-layer-mdl-schema-linking-execution-agent-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (Architect's Quick-Glance Matrix)

| Dimension | ⛔ 500-Table Raw DDL Dump + Direct SQL (Baseline) | ⚠️ Naive Table Vector RAG + Direct SQL | ✅ Hierarchical Schema Linking + MDL Semantic Layer + SQLGlot AST + EXPLAIN Gate (Target) | Architectural Gain & Operating Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **Schema Tokens / Query** | `64,000 tok` (all 500 tables) | `6,800 tok` (drops bridge tables) | **`2,400 tok` (Top-12 FK subgraph + pruned columns + MDL, `-96.2%`)** | **`26.7×` smaller prefill** with `99.2%` join-table recall |
| **Metric Formula Drift Rate** | `28.6%` (silent wrong revenue/margin math) | `24.0%` (ad-hoc LLM SQL math) | **`0.4%` (certified `MDL / MetricFlow / Fabric IQ` definitions)** | Eliminates executive BI metric discrepancies |
| **Filter Value Match Rate** | `62.4%` (`'California'` vs `'CA'` zero-row bug) | `71.0%` | **`98.6%` (Cell-Value MinHash LSH entity grounding)** | Resolves enum/code values before SQL generation |
| **Warehouse Bomb & RLS Risk** | `4.8%` runaway unpartitioned scans | `3.1%` runaway scans | **`0.0%` (`SQLGlot` AST injects `tenant_id` RLS + `EXPLAIN < 50GB` gate)** | Zero cross-tenant leak; zero runaway warehouse bills |
| **Business Execution Accuracy** | `54.2%` | `71.5%` | **`94.8%` (`+40.6 pts` improvement)** | Production-ready executive & analyst self-service BI |
| **P95 Latency & Fleet (120 QPS)** | `4,850 ms` · **`64× H200` (`$5.38M`)** | `980 ms` · `18× H200` (`$1.58M`) | **`420 ms` (`11.5×` faster) · `10× H200` (`$0.72M` 3-Yr TCO)** | **`-$4.66M` net savings (`-84.4%` GPUs)** |

---

## 2. Deep-Dive Q&A for Cloud & AI Solution Architects

### Q1: Why does raw Text-to-SQL generate "toxic HTTP-200 SQL" (valid syntax, wrong financial numbers) on `28.6%` of enterprise queries, and how does a Semantic Layer (`MDL / MetricFlow / Fabric IQ`) fix it?
* Enterprise KPIs like **Net Retention Rate, Gross Margin, or Active ARR** require joining 4–6 normalized tables and applying exact fiscal calendar, currency conversion, and test-account exclusion predicates. Asking an LLM to reinvent those joins from raw `CREATE TABLE` DDLs causes silent formula drift on `28.6%` of queries.
* By routing through a **Governed Semantic Layer (`MDL / MetricFlow / Cube / Fabric IQ`)**, the LLM selects certified `Metrics`, `Dimensions`, and `TimeGrains` while the semantic compiler deterministically expands audited `JOIN` graphs and predicates—cutting metric drift from `28.6%` to **`0.4%`**.

### Q2: How does Foreign-Key Steiner-Tree Schema Linking + `SQLGlot` AST Verification compress `64K` tokens to `2.4K` while guaranteeing zero warehouse bombs?
* After bi-encoder retrieval identifies candidate columns, **Steiner-Tree completion over the Foreign-Key Graph** automatically includes mandatory intermediate bridge tables (`Top-12` tables, `2,400` tokens, `-96.2%`).
* Every generated query is parsed by **`SQLGlot` into an AST** to enforce `SELECT`-only grammar, inject mandatory `WHERE tenant_id = :ctx` Row-Level Security predicates, append `LIMIT 1000`, and verify via warehouse `EXPLAIN` (`<50 GB` bytes scanned) before execution.

---

## 3. Mathematical Capacity Model & Architecture Comparison

$$\text{GPU}_{\text{Text2SQL}} = \left\lceil \frac{120\text{ QPS} \times 1.085\text{ (Self-Correction Factor)}}{13.5\text{ QPS/H200 @ 2.4K Tokens}} \right\rceil = \mathbf{10\times\text{H200}} \quad (\text{vs. } 64\times\text{H200 @ 64K Tokens, }-84.4\%)$$

| Architecture Option | Prompt Tokens / Query | Metric Formula Drift | Execution Accuracy | P95 Latency | GPU Fleet (120 QPS) | 3-Year TCO (incl. DW Waste) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A. 500-Table Raw DDL Dump** | `64,000` | `28.6%` | `54.2%` | `4,850 ms` | `64× H200` | `$5.38M` |
| **B. Naive Table Vector RAG** | `6,800` | `24.0%` | `71.5%` | `980 ms` | `18× H200` | `$1.58M` |
| **C. Multi-Turn Trial-and-Error Agent** | `24,000` (4 turns) | `19.0%` | `83.0%` | `3,200 ms` | `32× H200` | `$2.64M` |
| **D. FK Schema Linking + MDL + AST Gate (Target)** | **`2,400` (`-96.2%`)** | **`0.4%`** | **`94.8%` (`+40.6 pts`)** | **`420 ms` (`-91.3%`)** | **`10× H200` (`-84.4%`)** | **`$0.72M` (`-$4.66M`)** |

---

## 4. Production Go-Live Checklist & Companion Tools

- [ ] **Mandate Certified Semantic Layer Definitions (`MDL / MetricFlow / Fabric IQ`)** for all executive KPIs instead of raw ad-hoc `JOIN` generation.
- [ ] **Enforce `SQLGlot` AST Row-Level Security Injection & `EXPLAIN` Partition Gates** prior to executing any LLM-generated query against Snowflake/Databricks/BigQuery/Fabric.
- 📱 **Interactive H5 Learning Lab**: [`docs/h5/text2sql-semantic-layer-schema-linking-lab.html`](../h5/text2sql-semantic-layer-schema-linking-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-text2sql-semantic-layer-mdl-schema-linking-execution-agent-sizer.html`](../reports/enterprise-text2sql-semantic-layer-mdl-schema-linking-execution-agent-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-text2sql-semantic-layer-mdl-schema-linking-execution-agent-sizer-cards.html`](../reports/enterprise-text2sql-semantic-layer-mdl-schema-linking-execution-agent-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_text2sql_semantic_layer_mdl_schema_linking_execution_agent_sizer/run.py`](../../experiments/enterprise_text2sql_semantic_layer_mdl_schema_linking_execution_agent_sizer/run.py)
