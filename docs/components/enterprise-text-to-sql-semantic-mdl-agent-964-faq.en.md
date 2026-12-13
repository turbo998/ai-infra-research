# Enterprise Text-to-SQL, Agentic BI & Data Warehouse Agent Selection (**`Fabric Data Agent` vs. `Databricks Genie` vs. `Snowflake Cortex` vs. `Self-Hosted Semantic MDL`**) Sizer (`#964`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-text-to-sql-semantic-mdl-agent-964-faq.md`)](enterprise-text-to-sql-semantic-mdl-agent-964-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#579`)**: **[Open 800-Table DDL Reduction Calculator, Fabric vs. Genie vs. Cortex vs. Self-Hosted Matrix & SQL AST Gate H5 Lab](../h5/text-to-sql-semantic-mdl-agent-964-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-text-to-sql-semantic-mdl-agent-964-sizer.html](../reports/enterprise-text-to-sql-semantic-mdl-agent-964-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-text-to-sql-semantic-mdl-agent-964-cards.html](../reports/enterprise-text-to-sql-semantic-mdl-agent-964-cards.html)**
> 🔗 **Related Deep Dives**: [Agent Protocols & Top-8 Tool RAG (`#956`)](enterprise-mcp-a2a-tool-rag-obo-governance-956-faq.en.md) · [Enterprise RAG 2.0 Selection (`#950`)](enterprise-milestone-950-rag20-platform-40round-atlas-faq.en.md)

![Enterprise Text-to-SQL & Semantic MDL Agent Summary](../../assets/svg/enterprise-text-to-sql-semantic-mdl-agent-964-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Dumping `800` Raw Warehouse Table DDLs (`64,000` Tokens) Collapses SQL Accuracy to `58.2%` and Burns `40× H200 ($2.88M)`**:
   - Raw physical schemas contain cryptic column names, unverified join paths, and zero business KPI definitions — causing fan-out join hallucinations (`58.2%` execution accuracy) and `2,800 ms` `TTFT`.
2. **Governed Semantic Layer (`MDL`) + `Top-10` Foreign-Key Subgraph Retrieval (`-95.0%` DDL Tokens, `92.6%` Accuracy, `12× H200 = $0.86M`, Saving `-$2.02M / -70.0%`)**:
   - Binding canonical business metrics in a **Semantic Layer (`Power BI Semantic Model / Unity Catalog / Snowflake Semantic YAML / WrenAI MDL`)**, retrieving the **`Top-10` Foreign-Key-connected table subgraph (`3,200` tokens, `-95.0%`)** with `Top-5` cell-value enum matches, and gating execution with **`sqlglot` AST read-only + RLS injection + `EXPLAIN` dry-run self-correction** lifts execution accuracy from `58.2%` to **`92.6%`** and cuts fleet size from `40× H200 ($2.88M)` to **`12× H200 ($0.86M, saving -$2.02M / -70.0%)`**.

| Data Agent Platform | Semantic Foundation | Row-Level Security (`RLS`) | Best Enterprise Fit |
| :--- | :--- | :--- | :--- |
| **`Microsoft Fabric Data Agent`** | **Native `Power BI Semantic Model / DAX`** | **⭐⭐⭐⭐⭐ Native Entra ID + OneLake RLS** | **Enterprises standardized on Microsoft Fabric & Power BI** |
| **`Databricks AI/BI Genie`** | **Unity Catalog PK/FK + Certified Metric Views** | **⭐⭐⭐⭐⭐ Native Unity Catalog Row/Column Masks** | **Databricks Lakehouse-centric data engineering teams** |
| **`Snowflake Cortex Analyst`** | **Declarative `Semantic Model YAML`** | **⭐⭐⭐⭐⭐ Native Snowflake RBAC Roles** | **Snowflake-centric analytics & retail/finance warehouses** |
| **Self-Hosted (`WrenAI / Vanna + SGLang`)** | **Open `MDL` + `Top-10` FK Subgraph + `sqlglot`** | ⭐⭐⭐⭐ (`sqlglot` AST `WHERE` rewrite) | **Air-gapped on-prem or heterogeneous multi-DB federation** |

---

## ✅ 2. Pre-Production Checklist

- [ ] Define canonical business KPIs in a **Semantic Layer (`MDL`)**, retrieve connected foreign-key subgraphs (`≤ 10` tables), and enforce **`sqlglot` AST read-only validation + `EXPLAIN` dry-run verification** before running any generated SQL.
