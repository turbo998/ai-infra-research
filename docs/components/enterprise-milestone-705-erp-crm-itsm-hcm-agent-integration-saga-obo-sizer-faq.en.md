# 🏆 Milestone `#705`: Enterprise Core Systems (`SAP S/4HANA · Salesforce · ServiceNow · Workday`) AI Agent Integration, `Entra OBO` Identity Pass-Through, `Temporal Saga` Rollback & 3-Year TCO Sizer (`#705`)

> **Language / 语言**: [简体中文](./enterprise-milestone-705-erp-crm-itsm-hcm-agent-integration-saga-obo-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/milestone-705-erp-crm-itsm-hcm-agent-integration-saga-obo-sizer-lab.html) · [🧮 Interactive Capacity Sizer](../reports/enterprise-milestone-705-erp-crm-itsm-hcm-agent-integration-saga-obo-sizer.html) · [🃏 7-Card 4:5 Visual Report](../reports/enterprise-milestone-705-erp-crm-itsm-hcm-agent-integration-saga-obo-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_milestone_705_erp_crm_itsm_hcm_agent_integration_saga_obo_sizer/run.py)

---

## 📌 3-Minute Executive Summary for Cloud & AI Solution Architects

When integrating AI Agents with enterprise Systems of Record (**`SAP S/4HANA`, `Salesforce`, `ServiceNow`, and `Workday`** across an `8,000`-employee enterprise at `220 QPS`), buying all four vendor-native AI add-ons separately (`SAP Joule + Salesforce Agentforce + ServiceNow Now Assist Pro Plus + Workday Illuminate`) costs **`$4.85M/yr` (`$14.55M` over 3 years)**—yet **leaves `64.0%` of cross-system workflows (`Quote-to-Cash`, `Procure-to-Pay`, `Hire-to-Retire`) broken at system boundaries (`36.0%` auto-completion)**. Conversely, letting custom agents call ERP/CRM REST APIs with shared admin keys introduces **`11.4%` unauthorized write risk** and **`6.8%` partial-failure dirty writes**.

This **`#705` Milestone Playbook** establishes the **Unified Cross-System Agentic Mesh (`Scheme C`)**:

1. **Decouple Cross-System Orchestration from Vendor Storage**:
   - Treat SAP, Salesforce, ServiceNow, and Workday as deterministic transactional stores exposed via schema-validated **MCP Servers**, while running cross-system orchestration on **`Azure AI Foundry / LangGraph + Temporal Durable Saga + 24× H200 Shared Pool`**.
2. **Three Mandatory Transactional Guardrails (`0.0%` Dirty Writes & `0.0%` RBAC Bypass)**:
   - **`Entra ID On-Behalf-Of (OBO)` → `SAP Principal Propagation / Salesforce OAuth`** (enforces user-level ERP permissions);
   - **`SHA-256` Idempotency Keys + `Temporal Saga` Compensating Rollback BAPI/REST Actions**;
   - **`≥$5,000` Zero-GPU-Memory Human-in-the-Loop (`HITL`) Approval Cards**, lifting cross-system auto-completion to **`96.4%`** and cutting 3-year TCO by **`-71.5%` (`$14.55M → $4.15M`, saving `$10,398,192`)**.

![Milestone #705 Core Enterprise Systems AI Integration Summary](../../assets/svg/enterprise-milestone-705-erp-crm-itsm-hcm-agent-integration-saga-obo-sizer-faq-summary.svg)

---

## 📊 Three-Scheme Cross-System Completion, Transaction Safety & 3-Year TCO Matrix (`8,000` Employees)

| Dimension | Scheme A: 4 Separate Vendor Native AI Add-Ons<br>(`Joule + Agentforce + Now Assist + Illuminate`) | Scheme B: Direct LLM REST Calls<br>(Shared Admin Key, No Saga) | Scheme C (`#705` Recommended): Unified `MCP OBO Gateway + Temporal Saga + 24× H200` |
| :--- | :---: | :---: | :---: |
| **Shared GPU Pool** | `0` *(4× SaaS AI Uplifts)* | `28× H200` | **`24× H200` (Unified Cross-System Pool)** |
| **Cross-System Auto-Completion** | `36.0%` ❌ *(siloed bots)* | `74.5%` | **`96.4%` ✅ (`Quote-to-Cash` / `Hire-to-Retire`)** |
| **Partial-Failure Dirty Write Rate** | `4.2%` | **`6.8%` ❌** | **`0.0%` ✅ (`SHA-256` Idempotency + `Saga` Rollback)** |
| **Unauthorized ERP Write Rate** | `0.0%` | **`11.4%` ❌** | **`0.0%` ✅ (`Entra OBO` Principal Propagation)** |
| **3-Year Total TCO** | `$14,550,000` | `$4,860,000` | **`$4,151,808` (Saves `$10,398,192` / `-71.5%`)** |
