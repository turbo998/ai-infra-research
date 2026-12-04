# Enterprise Conversational BI & `Text-to-SQL` Platform Selection Guide: `Microsoft Fabric Data Agent / Databricks Genie / Snowflake Cortex` vs. `Unified Semantic Layer (MDL) + 2×L40S Schema Pruning + 12×H200 XGrammar SQL Agent` Sizer (`#761`)

> **Language / 语言**: [简体中文](./enterprise-conversational-bi-text2sql-semantic-mdl-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/conversational-bi-text2sql-semantic-mdl-lab.html) · [🧮 Interactive HTML Sizer](../reports/enterprise-conversational-bi-text2sql-semantic-mdl-sizer.html) · [🃏 7-Card 4:5 Visual Report](../reports/enterprise-conversational-bi-text2sql-semantic-mdl-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_conversational_bi_text2sql_semantic_mdl_sizer/run.py)

![Enterprise Conversational BI & Text-to-SQL Semantic MDL Sizer Summary](../../assets/svg/enterprise-conversational-bi-text2sql-semantic-mdl-sizer-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Dumping `2,400` Raw Warehouse Table DDLs (`48,000` Tokens/Query) into an LLM Yields Only `58.4%` SQL Accuracy and Burns `64× H200`**:
   - Raw physical tables lack canonical metric formulas (`Net Revenue`, `Adjusted EBITDA`, `Churn`) and contain hundreds of ambiguous column names (`amount`, `status`), causing severe join/metric hallucinations while consuming `48,000` prefill tokens per query.
2. **Unified Semantic Layer (`MetricFlow / Cube / Power BI MDL`) + Two-Stage Foreign-Key Graph Schema Pruning (`2× L40S`: `2,400 → Top-10` Tables = `1,600` Tokens) + `12× H200` (`XGrammar` SQL CFG + `EXPLAIN` Cost Gate + `Entra OBO` RLS)**:
   - Cuts prompt tokens by **`-96.7%` (`48,000 → 1,600` tokens)**, lifts complex SQL execution accuracy from `58.4%` to **`95.4%` (`0.0%` unauthorized table access)**, accelerates `P99 E2EL` by **`4.54×` (`8.40 → 1.85 s`)**, shrinks `H200` fleet by **`-81.2%` (`64 → 12× H200` + `2× L40S`)**, and saves **`$7.02M` (`-81.2%`) over 3 years** compared to per-seat/credit cloud BI licensing across `8,000` business users (`160 QPS`).

---

## 📊 2. 4-Way Conversational BI & Text-to-SQL Architecture Matrix (`8,000` Users · `160 QPS` · `2,400` Tables)

| Metric | 1. Cloud Per-Seat / Credit BI AI<br>(`8,000` Users High-Frequency) | 2. Raw DDL Self-Hosted<br>(`64× H200` · `48K` DDL Tok/Req) | 3. Vector Table Filter Only<br>(`24× H200` · No Semantic MDL) | 4. `#761` Semantic `MDL` +<br>**`2×L40S` Prune + `12×H200` (`XGrammar+OBO`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Schema Prompt Tokens / Query** | Cloud Internal | `48,000 Tok` ❌ | `3,200 Tok` | **`1,600 Tok` (`-96.7%`)** |
| **Provisioned GPU Fleet** | Cloud Credits / CU | `64× H200` | `24× H200` | **`2× L40S + 12× H200` (`-81.2%` H200s)** |
| **End-to-End `P99 E2EL`** | `3.20 s` | `8.40 s` ❌ | `2.65 s` | **`1.85 s` ✅ (`4.54×` faster)** |
| **Complex Metric SQL Accuracy** | `88.5%` | `58.4%` ❌ | `79.6%` ⚠️ | **`95.4%` ✅ (`MDL` + `XGrammar`)** |
| **RLS Breach / Runaway Query Rate** | `0.0%` | `4.2%` ❌ | `1.8%` ❌ | **`0.0%` ✅ (`Entra OBO` + `EXPLAIN` Gate)** |
| **3-Year All-In TCO (`USD`)** | `$8,640,000` | `$4,175,616` | `$1,565,856` | **`$1,624,000` (Saves `$7.02M / -81.2%`)** |

---

## ✅ 3. Pre-Production Architect Checklist

- [ ] **Define Canonical Business Metrics in a Semantic Layer (`Power BI Semantic Model / MetricFlow / Cube MDL`)** before exposing Text-to-SQL to business users.
- [ ] **Enforce `Entra ID OBO` Row/Column-Level Security (`RLS/CLS`)** and block runaway cartesian joins via pre-execution `EXPLAIN` cost thresholds.
