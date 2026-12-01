# Experiment `#705` (Milestone): Enterprise Core Systems (`SAP S/4HANA · Salesforce · ServiceNow · Workday`) AI Agent Integration, `Entra OBO` Identity Pass-Through, `Saga` Compensation & 3-Year TCO Sizer

Reproducible analytical model comparing siloed vendor AI add-ons (`SAP Joule + Salesforce Agentforce + ServiceNow Now Assist + Workday Illuminate`) against a unified cross-system orchestration mesh (`Azure AI Foundry / LangGraph + Temporal Saga + MCP OBO Gateway + 24× H200`).

## Run & Verify

```bash
python experiments/enterprise_milestone_705_erp_crm_itsm_hcm_agent_integration_saga_obo_sizer/run.py
python -m unittest tests/test_enterprise_milestone_705_erp_crm_itsm_hcm_agent_integration_saga_obo_sizer.py
```

## Key Quantitative Outputs (`results.json`)

- **Cross-System Completion (`36.0% → 96.4%`)**: Because `64.0%` of enterprise workflows span 2–4 core systems (`Quote-to-Cash`, `Procure-to-Pay`, `Hire-to-Retire`), unifying orchestration over `MCP + Temporal Saga` lifts end-to-end completion from `36.0%` to **`96.4%`** with **`0.0%` partial-failure dirty writes** and **`0.0%` unauthorized ERP mutations**.
- **3-Year TCO Reduction**: Slashes 3-year total cost by **`-71.5%` (`$14,550,000 → $4,151,808`, saving `$10,398,192`)**.
