# Experiment `#703`: Enterprise Knowledge Search & `10,000`-Seat Employee Copilot Selection (`Microsoft 365 Copilot` vs. `Glean` vs. `15/85 Role-Tiered Dify/RAGFlow + Azure AI Search/Milvus + vLLM`) Sizer

Reproducible analytical model evaluating `10,000`-employee knowledge search and copilot licensing vs. capacity-pooled infrastructure (`40M` documents, `180 QPS` peak).

## Run & Verify

```bash
python experiments/enterprise_knowledge_search_copilot_m365_glean_dify_ragflow_sizer/run.py
python -m unittest tests/test_enterprise_knowledge_search_copilot_m365_glean_dify_ragflow_sizer.py
```

## Key Quantitative Outputs (`results.json`)

- **Role-Tiered `15 / 85` Hybrid Architecture (`Scheme C`)**: Assigns `1,500` heavy Office/Teams power users (`15%`) to `M365 Copilot` (`$30/seat/mo`) and serves `8,500` general/frontline employees (`85%`) via a shared `Dify/RAGFlow + Azure AI Search/Milvus + 4× L40S + 16× H200 vLLM` pool with `<90s` webhook ACL sync.
- **3-Year TCO Savings**: Cuts 3-year total cost by **`-72.9%` (`$10,800,000 → $2,923,632`, saving `$7,876,368`)** with `0.0%` ACL document permission leakage and `94.1%` `NDCG@5`.
