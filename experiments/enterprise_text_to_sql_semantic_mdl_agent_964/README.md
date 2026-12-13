# Experiment `#964`: Enterprise Text-to-SQL & Data Agent Selection (`Fabric Data Agent` vs. `Databricks Genie` vs. `Snowflake Cortex` vs. `Semantic MDL`) Sizer

Reproducible analytical model for `#964` (`#579` H5 Lab): evaluates replacing raw `800`-table DDL stuffing (`64,000` tokens, `58.2%` accuracy, `40× H200 = $2.88M`) with a Governed Semantic Layer (`MDL`) + `Top-10` Foreign-Key-connected subgraph retrieval (`3,200` tokens, `-95.0%`) + `sqlglot` AST gate + `EXPLAIN` dry-run self-correction, lifting accuracy to `92.6%` and shrinking fleet to `12× H200 ($0.86M, saving -$2.02M / -70.0%)`.

```powershell
python experiments\enterprise_text_to_sql_semantic_mdl_agent_964\run.py
python -m unittest tests\test_enterprise_text_to_sql_semantic_mdl_agent_964.py
```
