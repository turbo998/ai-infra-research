# Experiment `#701`: Enterprise Omnichannel AI Contact Center Architecture & Platform Selection (`Azure Dynamics/Foundry` vs. `Amazon Connect/Bedrock` vs. `Genesys Cloud AI` vs. `Hybrid AKS + LiveKit + vLLM/SGLang`) & 3-Year TCO Sizer

Reproducible analytical model for a `2,500`-concurrent-seat (`4.5M` contacts/mo, `6.3M` voice mins/mo, `165 QPS` peak) omnichannel enterprise contact center.

## Run & Verify

```bash
python experiments/enterprise_omnichannel_ai_contact_center_cloud_vs_selfhosted_sizer/run.py
python -m unittest tests/test_enterprise_omnichannel_ai_contact_center_cloud_vs_selfhosted_sizer.py
```

## Key Quantitative Outputs (`results.json`)

- **4-Platform TCO Crossover**: `<150` seats → Commercial CCaaS (`Genesys`); `150–800` seats → Cloud Managed (`Azure ACS + Speech + Foundry P65 PTU` or `AWS Connect + Bedrock`); `>800` seats → **Hybrid `AKS + LiveKit + 4× L40S + 16× H200 vLLM/SGLang + Cloud PTU Burst` (`Scheme C`)**.
- **Performance & 3-Year Savings (`2,500` Concurrent Sessions)**: Cuts voice mouth-to-ear (`M2E`) `P99` latency from `780 ms` to **`345 ms` (`2.26×` faster)**, lifts Tier-1 AI self-service containment to **`72.0%`** (with real-time Agent Assist on the remaining `28.0%`), and reduces 3-year TCO by **`-68.4%` (`$6,372,000 → $2,013,192`, saving `$4,358,808`)**.
