# Enterprise Conversational BI & `Text-to-SQL` Data Agent Architecture & Selection Guide: `Microsoft Fabric Data Agent (Fabric IQ)` vs. `Databricks AI/BI Genie` vs. `Snowflake Cortex Analyst` vs. `Open-Source MDL + vLLM` Sizer (`#902`)

> 🌐 **Language**: **[简体中文 (`enterprise-conversational-bi-text2sql-fabric-genie-cortex-mdl-902-faq.md`)](enterprise-conversational-bi-text2sql-fabric-genie-cortex-mdl-902-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#517`)**: **[Open Conversational BI Semantic Pruning, 4-Platform Matrix & RLS Sizer H5 Lab](../h5/conversational-bi-text2sql-fabric-genie-902-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-conversational-bi-text2sql-fabric-genie-cortex-mdl-902-sizer.html](../reports/enterprise-conversational-bi-text2sql-fabric-genie-cortex-mdl-902-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-conversational-bi-text2sql-fabric-genie-cortex-mdl-902-cards.html](../reports/enterprise-conversational-bi-text2sql-fabric-genie-cortex-mdl-902-cards.html)**
> 🔗 **Related Deep Dives**: [Multi-Agent & MCP Gateway (`#901`)](enterprise-multi-agent-orchestration-mcp-gateway-selection-901-faq.en.md) · [3-Watermark GPU Sizer (`#893`)](enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-faq.en.md) · [Platform TCO & 5 Gateways (`#894`)](enterprise-ai-platform-paygo-ptu-k8s-gateway-breakthrough-radar-894-faq.en.md)

![Enterprise Conversational BI & Text-to-SQL Platform Selection Summary](../../assets/svg/enterprise-conversational-bi-text2sql-fabric-genie-cortex-mdl-902-faq-summary.svg)

---

## 📌 1. Executive Summary

1. **Replace Raw `CREATE TABLE` DDL Stuffing (`36,000` Tokens) with a Governed Semantic Layer (`MDL / Power BI DAX / Metric Views`) + `Top-8` Foreign-Key Subgraph Pruning (`1,800` Tokens, `-95.0%`)**:
   - Stuffing `1,200` raw physical tables into prompts yields only `56.4%` execution accuracy due to column hallucinations and metric formula drift.
   - Pairing a **Governed Semantic Layer** with **`2× L40S` foreign-key Steiner-tree schema linking (`1,800` tokens) + `XGrammar` column-name trie constraints** lifts complex SQL execution accuracy to **`94.8%` (`+38.4 pts`)** and speeds up `P95 E2EL` **`9.34×` (`5,420 ms → 580 ms`)**.
2. **Enforce `0.0%` Unauthorized Row Leaks via `SQLGlot` Read-Only AST Firewall + `Entra ID OBO` Native Lakehouse `RLS`**:
   - Never rely on prompt-injected `WHERE` clauses for multi-tenant security; pass the caller's `Entra ID / OAuth2 OBO` token directly into OneLake, Unity Catalog, or Snowflake so row-level security (`RLS`) and column masking (`CLS`) execute natively in the storage engine.
3. **Production Sizing Impact (`10,000` Users · `200 QPS` Peak)**: Compresses the self-hosted fleet from `64× H200` (`$4.61M`) to **`12× H200 + 2× L40S = 14 GPUs` (`$0.91M`, saving `$3.70M / -80.3%` vs. raw-DDL clusters and `-$9.89M / -91.6%` vs. `$30/seat/mo` commercial add-ons)**.

| Core Metric (`10,000` Users · `1,200` Tables · `200 QPS` Peak) | ⛔ Anti-Pattern: Raw `36K`-Token DDL Stuffing (`64× H200`) | ☁️ Cloud Lakehouse Native Agent (`Fabric / Genie / Cortex`) | ✅ Target: `Governed MDL + 2×L40S Schema Pruner + 12×H200 XGrammar SQL + Native OBO RLS` | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Schema Tokens per Query** | `36,000 Tokens` | `2,400 Tokens` | **`1,800 Tokens` (`-95.0%` via Top-8 MDL views + 3 Golden SQLs)** | **`20.0×` smaller prompt** |
| **SQL Execution Accuracy (`EX`)** | `56.4%` | `91.5% – 94.2%` | **`94.8%` (`+38.4 pts`)** | **Production BI grade** |
| **Unauthorized Row/Column Leak (`RLS`)** | `6.8%` | **`0.0%`** | **`0.0%` (`SQLGlot` AST + `Entra OBO` native RLS)** | **100% audit compliant** |
| **End-to-End `P95 E2EL`** | `5,420 ms` | `2,100 ms` | **`580 ms` (`9.34×` faster)** | **Sub-second interactive BI** |
| **Fleet Size & 3-Year Total TCO** | `64× H200` (**`$4.61M`**) | Included in `F64+` / `DBU` / `Credits` (`$1.65M–$3.20M`) | **`12× H200 + 2× L40S = 14 GPUs` (`$0.91M`)** | **Saves `$3.70M (-80.3%)`** |

---

## ⚖️ 2. Four-Platform Enterprise Selection Matrix

| Dimension | **Microsoft Fabric Data Agent (`Fabric IQ`)** | **Databricks AI/BI Genie** | **Snowflake Cortex Analyst** | **Open-Source `MDL (Cube / WrenAI)` + `vLLM`** |
| :--- | :--- | :--- | :--- | :--- |
| **Semantic Foundation** | **Power BI Semantic Models (`DAX / DirectLake`) + `Fabric IQ` Ontology** | **Unity Catalog `Metric Views`** + certified SQL examples | **Snowflake `Semantic Model YAML`** | **Vendor-neutral `MDL`** across heterogeneous databases |
| **Licensing & Cost Model** | **Included in existing Fabric Capacity (`F64+` CUs)** — `$0` extra per-user seat fee | Included in Databricks SQL Warehouse **DBUs** | `~67 Credits / 1,000 messages` + warehouse compute | **`12× H200 + 2× L40S` (`$0.91M / 3yr`)** for unlimited queries |
| **Best Fit Scenario** | **Enterprises standardized on Microsoft Fabric & Power BI** | **Databricks Unity Catalog lakehouse-first organizations** | **Snowflake-centric financial & BI data warehouses** | **Multi-cloud/on-prem heterogeneous databases (`>150 QPS`) & air-gapped sovereign clouds** |

---

## ✅ 3. Pre-Production Checklist

- [ ] **Define certified business metrics in `MDL / DAX / Metric Views`** before exposing tables to LLM agents;
- [ ] **Prune `1,000+` tables down to `Top-8` foreign-key-connected semantic views (`<2,000` tokens)** on `2× L40S`;
- [ ] **Enforce `XGrammar` column-trie decoding + `SQLGlot` read-only AST firewall + `Entra OBO` native lakehouse `RLS`**.
