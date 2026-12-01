# Experiment `#704`: Enterprise Agentic App Builder & Low-Code AI Platform Selection (`Copilot Studio + Azure AI Foundry` vs. `AWS Bedrock Agents` vs. `Dify Enterprise` vs. `LangGraph`) & Capacity Sizer

Reproducible analytical model evaluating how `50` business and IT teams build and operate `300` internal AI apps (`180M` agent steps/mo, `280 QPS` peak).

## Run & Verify

```bash
python experiments/enterprise_agentic_app_builder_copilot_studio_foundry_bedrock_dify_sizer/run.py
python -m unittest tests/test_enterprise_agentic_app_builder_copilot_studio_foundry_bedrock_dify_sizer.py
```

## Key Quantitative Outputs (`results.json`)

- **Dual-Track Control Plane + Shared Inference Data Plane (`Scheme C`)**: Pair `70%` Low-Code visual builders (`Copilot Studio / Dify Enterprise`) + `30%` Pro-Code stateful DAGs (`Azure AI Foundry / LangGraph`) over a unified `AI Gateway + MCP Registry + 28× H200` shared inference pool.
- **3-Year TCO Savings**: Cuts 3-year TCO by **`-60.2%` (`$4,590,000 → $1,826,832`, saving `$2,763,168` vs. per-message SaaS metering and `$2,870,736` vs. `72× H200` shadow-IT silos)** while accelerating app delivery lead time from `28.0` to **`3.2 days`**.
