# Enterprise Text-to-SQL, Conversational BI & Data Agent Selection (`Microsoft Fabric Data Agent` vs. `Databricks AI/BI Genie` vs. `Snowflake Cortex Analyst` vs. `Open-Source MDL + vLLM`), Semantic Governance, `RLS` & Capacity Sizer (`#702`)

> **Language / 语言**: [简体中文](./enterprise-conversational-bi-text2sql-fabric-genie-cortex-vllm-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/conversational-bi-text2sql-fabric-genie-cortex-vllm-sizer-lab.html) · [🧮 Interactive Capacity Sizer](../reports/enterprise-conversational-bi-text2sql-fabric-genie-cortex-vllm-sizer.html) · [🃏 7-Card 4:5 Visual Report](../reports/enterprise-conversational-bi-text2sql-fabric-genie-cortex-vllm-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_conversational_bi_text2sql_fabric_genie_cortex_vllm_sizer/run.py)

---

## 📌 3-Minute Executive Summary for Cloud & AI Solution Architects

When deploying Conversational BI (`Text-to-SQL`) across **`15,000` business users (`800` enterprise lakehouse tables, `120 QPS` peak)**, dumping raw `CREATE TABLE` DDLs (`24,000 tokens/query`) into a `70B` LLM fails in production: **execution accuracy languishes at `54.2%`** due to join-path ambiguity and metric drift, prefill consumes **`48× H200` (`4,850 ms` `P99` latency)**, and shared database service accounts expose a **`14.5%` Row-Level Security (`RLS`) breach risk**. Conversely, buying `$30/user/mo` per-seat BI add-on licenses for all `15,000` casual viewers costs **`$16.20M` over 3 years**!

This playbook establishes the 4-platform selection matrix and the **5-Stage Verified Semantic Architecture (`Scheme C`)**:

1. **Four Mainstream Platform Selection Boundaries**:
   - **`Microsoft Fabric Data Agent / Power BI Copilot`**: Best for enterprises standardized on Power BI / OneLake / Entra ID—reuses existing DAX measures and native `RLS` on shared Fabric capacity (`F64+`) without per-viewer seat taxes (`93.2%` accuracy).
   - **`Databricks AI/BI Genie`**: Best for Delta Lake / Unity Catalog estates using certified Metric Views (`93.5%` accuracy).
   - **`Snowflake Cortex Analyst`**: Best for Snowflake-centric EDW estates using declarative YAML semantic models (`93.4%` accuracy).
   - **`#702` Cross-Engine Hybrid (`WrenAI / Cube MDL` + Golden-SQL Retriever + `SQLGlot AST` Gate + `16× H200 vLLM`)**: Best for heterogeneous multi-database estates (`>80 QPS`), achieving **`93.8%` execution accuracy** while cutting prompt tokens by **`-84.0%` (`24,000 → 3,840 tok`)**, slashing GPUs by **`-66.7%` (`48 → 16× H200`)**, enforcing **`0.0%` RLS bypass via Entra OBO pass-through**, and saving **`$2.09M` vs. raw-DDL clusters and `$15.16M` vs. blanket per-seat licensing over 3 years**.

![Enterprise Text-to-SQL & Conversational BI Selection Summary](../../assets/svg/enterprise-conversational-bi-text2sql-fabric-genie-cortex-vllm-sizer-faq-summary.svg)

---

## 📊 Three-Scheme Accuracy, `RLS` Security & 3-Year TCO Matrix (`15,000` Users, `120 QPS`)

| Dimension | Scheme A: Naive Raw-DDL Dump (`24K` Tok)<br>(`48× H200` + Shared DB Account) | Scheme B: Blanket `$30/Seat/Mo` Commercial Add-On<br>(`15,000` Seats) | Scheme C (`#702` Recommended): Verified `MDL` Semantic Layer + `Golden SQL` + `16× H200` |
| :--- | :---: | :---: | :---: |
| **Prompt Tokens per Query** | `24,000 Tokens` | `4,200 Tokens` | **`3,840 Tokens` (`-84.0%` via Top-12 MDL linking)** |
| **SQL Execution Accuracy** | `54.2%` ❌ | `91.8%` ✅ | **`93.8%` ✅ (`+39.6 pts` vs. Scheme A)** |
| **`RLS` Permission Breach Risk** | **`14.5%` ❌** | `0.0%` ✅ | **`0.0%` ✅ (`SQLGlot AST` + `OBO` native DB `RLS`)** |
| **End-to-End `P99` Latency** | `4,850.0 ms` ❌ | `1,420.0 ms` | **`680.0 ms` ✅ (`7.13×` faster)** |
| **Deployed `H200` Fleet** | `48× H200` | `0` *(per-seat SaaS)* | **`16× H200` (`-66.7%` vs. Scheme A)** |
| **3-Year Total TCO** | `$3,131,712` | `$16,200,000` | **`$1,043,904` (Saves `$2.09M` vs. A / `$15.16M` vs. B)** |
