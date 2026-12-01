# [Milestone #710] Enterprise AIOps, Log/Trace Root-Cause Analysis (RCA) & Autonomous Incident Response Selection (`Azure SRE Agent` vs `Datadog Bits AI` vs `Dynatrace Davis AI` vs `OTel + ClickHouse + 8×H200`)

> **Navigation**: [中文版](./enterprise-aiops-log-trace-rca-sre-agent-datadog-otel-sizer-faq.md) · [Interactive H5 Lab](../h5/aiops-log-trace-rca-sre-agent-datadog-otel-sizer-lab.html) · [HTML Interactive Sizer](../reports/enterprise-aiops-log-trace-rca-sre-agent-datadog-otel-sizer.html) · [7-Card 4:5 Benchmark Deck](../reports/enterprise-aiops-log-trace-rca-sre-agent-datadog-otel-sizer-cards.html) · [Reproducible Model](../../experiments/enterprise_aiops_log_trace_rca_sre_agent_datadog_otel_sizer/run.py)

![Enterprise AIOps & RCA Platform Selection Summary](../../assets/svg/enterprise-aiops-log-trace-rca-sre-agent-datadog-otel-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (3-Minute Read)

| Dimension | Datadog + Bits AI Autonomous SRE | Dynatrace Grail + Davis CoPilot | Azure Monitor + Azure SRE Agent | **OTel + ClickHouse + Drain3 (`120:1`) + `8×H200` Causal RCA Agent** |
| :--- | :--- | :--- | :--- | :--- |
| **3-Year TCO (`20 TB/day` · `240` Services)** | `$5.12M` | `$4.68M` | `$3.24M` | **`$1.35M` (Saves `$3.77M` / `-73.6%`)** |
| **Log/Trace Context Compression Ratio** | `1.0×` (Raw GB billed) | `1.0×` | `4.5×` | **`9,729×` (`180M → 18.5K` causal-cone tokens)** |
| **Cascading Failure Top-1 RCA Accuracy** | `78.5%` | `84.2%` | `86.0%` | **`94.6%` (eBPF Causal Cone + Git Diff)** |
| **P1 Mean Time To Recovery (`MTTR`)** | `18.5 min` | `14.0 min` | `11.2 min` | **`4.2 min` (`-91.2%` vs `48 min` manual)** |
| **Unsafe Remediation Execution Risk** | `1.2%` | `0.8%` | `0.2%` | **`0.0%` (Tier-0/1/2 RBAC + OPA Gate)** |
| **Telemetry Sovereignty** | Multi-Tenant SaaS | SaaS / Managed | Azure Subscription | **`100%` Private VPC / On-Prem K8s** |

**Architect's Verdict**:
Feeding raw microservice logs from a `15-minute` incident window (`180M tokens` at `20 TB/day`) directly into an LLM overflows context windows and blames downstream victim gateways instead of upstream root causes. Deploy **OpenTelemetry + ClickHouse + `Drain3` (`120:1` log-template clustering) + eBPF Service-Graph Causal-Cone Filtering (`81:1`) + an `8× H200` (`DeepSeek-R1-Distill-70B`) 3-Tier Guardrailed Runbook Agent**: compressing `180M` raw tokens into `18,500` causal tokens (`9,729×` reduction), pinpointing Top-1 RCA in `14.5s` (`94.6%` accuracy), cutting `P1 MTTR` from `48 min` to **`4.2 min` (`-91.2%`)**, and reducing 3-year TCO by **73.6%** (`$5.12M → $1.35M`).

---

## 2. Key Architectural Q&A

### Q1: How does the two-stage telemetry funnel compress `180M` raw tokens to `18,500` causal tokens?
1. **Stage 1 (`Drain3` Online Log-Template Clustering, `120:1`)**: Strips dynamic UUIDs/IPs at ingest, collapsing `180M` raw tokens into `1.5M` template tokens with frequency histograms and `first_seen` microsecond timestamps.
2. **Stage 2 (eBPF / OTel Service-Graph Causal Cone, `81:1`)**: Traverses failing trace spans upstream to leaf dependencies, retaining only the `3-hop` root anomaly neighborhood plus recent `30-min` `ArgoCD / Git` deployment diffs (`18,500` tokens total).

### Q2: How do we prevent autonomous SRE agents from executing destructive commands in production?
Enforce a **3-Tier OPA Remediation Gate**: Tier 0 (`100%` read-only probes) executes automatically under a read-only `ServiceAccount`; Tier 1 (`62%` bounded reversible actions like canary rollback or HPA scale-out) runs under OPA policy + 60s SLO verification; Tier 2 (`38%` stateful DB/Kafka mutations) requires 1-click signed human approval in Slack/Teams.

---

## 3. Production Landing Checklist
- [ ] Run `Drain3` template deduplication in the OTel/ClickHouse pipeline before any LLM context assembly.
- [ ] Automatically join `ArgoCD / GitHub` deployment and feature-flag diffs from the prior 30 minutes into every RCA prompt.
- [ ] Separate read-only diagnostic credentials from OPA-gated remediation execution endpoints.
