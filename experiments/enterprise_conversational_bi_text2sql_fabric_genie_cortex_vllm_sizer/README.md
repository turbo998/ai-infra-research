# Experiment `#702`: Enterprise Text-to-SQL, Conversational BI & Data Agent Selection (`Microsoft Fabric Data Agent` vs. `Databricks AI/BI Genie` vs. `Snowflake Cortex Analyst` vs. `Open-Source MDL + vLLM`) & Capacity Sizer

Reproducible analytical model evaluating semantic-layer schema pruning, execution accuracy, row-level security (`RLS`), and 3-year TCO for a `15,000`-user (`800`-table, `120 QPS`) enterprise conversational BI platform.

## Run & Verify

```bash
python experiments/enterprise_conversational_bi_text2sql_fabric_genie_cortex_vllm_sizer/run.py
python -m unittest tests/test_enterprise_conversational_bi_text2sql_fabric_genie_cortex_vllm_sizer.py
```

## Key Quantitative Outputs (`results.json`)

- **Semantic Layer MDL + Schema Linking (`24,000 → 3,840 Tokens`, `-84.0%`)**: Compressing raw 800-table DDLs into curated Metric Views + Top-12 schema linking + 5 Golden-SQL few-shot examples lifts execution accuracy from `54.2%` to **`93.8%` (`+39.6 pts`)** while cutting `H200` GPUs from `48` to **`16` (`-66.7%`)**.
- **3-Year TCO Savings**: Saves **`$2,087,808`** vs. naive raw-DDL GPU clusters (`Scheme A`) and **`$15,156,096`** vs. `$30/seat/mo` blanket licensing across all `15,000` casual viewers (`Scheme B`).
