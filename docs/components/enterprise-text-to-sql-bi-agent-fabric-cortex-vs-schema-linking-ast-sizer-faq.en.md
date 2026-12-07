# Enterprise Text-to-SQL & BI Data Agent Selection: Fabric Data Agent / Cortex Analyst vs. Semantic MDL + 4×L40S Schema Linker + 16×H200 AST Sizer

> **Target Audience**: **Cloud & AI Solution Architects** designing executive conversational BI (ChatBI), self-service analytics agents, and multi-warehouse data assistants. This guide compares **raw 150-table DDL stuffing (`32K` tokens) and cloud-native BI agents (`Microsoft Fabric Data Agent`, `Snowflake Cortex Analyst`, `Databricks AI/BI Genie`) vs. a self-hosted 3-Stage Governed Text-to-SQL architecture (`Semantic MDL Layer + 4×L40S Foreign-Key Sub-Graph Schema Linker + 16×H200 XGrammar SQL AST Constrained Decoding + EXPLAIN Partition Gate`)**, proving why stuffing `150` raw physical table DDLs into an LLM yields `64.2%` Execution Accuracy (`EX`), `22.5%` hallucinated column retries, and `64× H200` GPUs (`$4.61M`), whereas **pruning to `Top-8` semantic views (`2,400` tokens, `-92.7%`) + live column-trie constrained decoding** eliminates column hallucinations (`0.0%`), lifts Execution Accuracy to **`93.8%` (`+29.6 pts`)**, and cuts 3-year GPU TCO to **`$1.25M` (saving `$3.36M / -72.9%`)**.
> - **中文伴侣版本 (Chinese Companion)**: [企业级 BI 问数（Text-to-SQL / Data Agent）与数据仓库智能分析平台选型指南](./enterprise-text-to-sql-bi-agent-fabric-cortex-vs-schema-linking-ast-sizer-faq.md)
> - **Interactive H5 Learning Lab (`#479`)**: [text-to-sql-bi-agent-fabric-cortex-vs-schema-ast-lab.html](../h5/text-to-sql-bi-agent-fabric-cortex-vs-schema-ast-lab.html)
> - **Standalone HTML Sizer**: [enterprise-text-to-sql-bi-agent-fabric-cortex-vs-schema-linking-ast-sizer.html](../reports/enterprise-text-to-sql-bi-agent-fabric-cortex-vs-schema-linking-ast-sizer.html)
> - **7-Card 4:5 Visual Deck**: [enterprise-text-to-sql-bi-agent-fabric-cortex-vs-schema-linking-ast-sizer-cards.html](../reports/enterprise-text-to-sql-bi-agent-fabric-cortex-vs-schema-linking-ast-sizer-cards.html)

![Enterprise Text-to-SQL BI Data Agent Sizer Summary](../../assets/svg/enterprise-text-to-sql-bi-agent-fabric-cortex-vs-schema-linking-ast-sizer-faq-summary.svg)

---

## 1. Executive Summary (`1,500` Warehouse Tables · `300 QPS` Conversational BI Queries)

| Metric | ⛔ Anti-Pattern: Raw `150-Table` DDL Stuffing (`32K` Tokens) | ☁️ Option A: `Microsoft Fabric Data Agent / Snowflake Cortex Analyst` | ✅ Option B (Recommended Multi-Engine): `Semantic MDL + 4×L40S Linker + 16×H200 AST SQL` | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Schema Context Tokens / Query** | `32,768 tokens` (`150` raw physical tables) | Governed semantic model (`≤20` views) | **`2,400 tokens` (`Top-8` MDL views + 3 sample values/column)** | **`-92.7%` prompt prefill** |
| **Syntax & Hallucinated Column Rate** | `22.5%` (Triggers multi-turn error retries) | `<1.5%` | **`0.0%` (`XGrammar` SQL AST + Live Catalog Column Trie)** | **Zero invalid SQL columns** |
| **Execution Accuracy (`EX`)** | `64.2%` (Ambiguous metrics & wrong JOINs) | `91.5%` (DAX / Semantic YAML grounded) | **`93.8%` (Governed MDL metrics + foreign-key sub-graph)** | **`+29.6 pts` accuracy gain** |
| **GPU Fleet & 3-Year TCO** | `64× H200` (**`$4.61M`**) | Billed via Fabric CUs / Snowflake Credits | **`16× H200 + 4× L40S = 20 GPUs` (`$1.25M`)** | **Saves `$3.36M` (`-72.9%`)** |

---

## 2. Production Landing Checklist

- [ ] **Semantic Modeling Layer (`MDL`)**: Never expose raw cryptic ODS/DWD tables directly to LLMs; define governed business metrics (`Net_Revenue`, `Active_Customers`) and sample enum values in an MDL layer;
- [ ] **Sub-Graph Schema Linking (`4× L40S`)**: Prune `1,500+` warehouse tables down to `Top-8` connected views (`2,400` tokens) before LLM inference;
- [ ] **AST Column-Trie Constraint & `EXPLAIN` Gate (`16× H200`)**: Mask out non-existent column names during decoding via `XGrammar` and run a read-only `EXPLAIN` check to enforce partition-key filters before executing warehouse queries.
