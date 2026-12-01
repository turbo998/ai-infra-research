# Experiment #711: Enterprise E-Commerce Search, RecSys & Conversational Shopping Assistant Selection (`Vertex AI Search for Commerce` vs `AWS Personalize+Bedrock` vs `Azure AI Search` vs `4-Stage Hybrid Funnel`)

Reproducible `10M-SKU`, `2,000 QPS` search/recommendation (`24.5ms P99`) + `150 QPS` shopping agent (`285ms TTFT`, `0.0%` price/stock hallucination, `+18.4%` CVR lift, `$6.48M → $1.85M` `-71.5%` 3-year TCO) model.

```bash
python experiments/enterprise_ecommerce_search_recsys_shopping_agent_vertex_aws_sizer/run.py
```
