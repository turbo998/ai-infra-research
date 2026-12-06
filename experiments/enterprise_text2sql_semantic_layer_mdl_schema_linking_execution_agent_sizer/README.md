# Experiment #819: Enterprise Text-to-SQL, Semantic Layer (MDL) & Schema-Linking Sizer

Reproduces the quantitative metrics for Guide `#819` (`enterprise-text2sql-semantic-layer-mdl-schema-linking-execution-agent-sizer-faq.md`):
- **Hierarchical FK Schema Linking (`500 → Top-12` tables)**: Shrinks schema prompt from `64,000` to **`2,400` tokens (`-96.2%`)**.
- **Governed Semantic Layer (`MDL / MetricFlow / Fabric IQ`) + `SQLGlot` AST Firewall + `EXPLAIN` Gate**: Cuts metric formula drift from `28.6%` to **`0.4%`**, lifts business execution accuracy from `54.2%` to **`94.8%` (`+40.6 pts`)**, cuts P95 latency from `4,850ms` to **`420ms` (`-91.3%`)**, and shrinks fleet from `64× H200` (`$5.38M`) to **`10× H200` (`$0.72M`)**, saving **`$4.66M`**.
