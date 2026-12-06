# Enterprise Stateful Multi-Agent Orchestration (`LangGraph` vs. `Temporal + MCP` vs. `Foundry Agent`), Dynamic Tool-Schema Pruning & `OBO` Zero-Trust Identity Sizer Guide (#809)

> **Language / 语言**: [简体中文](./enterprise-agentic-orchestration-langgraph-temporal-foundry-mcp-obo-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/agentic-orchestration-langgraph-temporal-foundry-mcp-obo-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-agentic-orchestration-langgraph-temporal-foundry-mcp-obo-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-agentic-orchestration-langgraph-temporal-foundry-mcp-obo-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_agentic_orchestration_langgraph_temporal_foundry_mcp_obo_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise Stateful Multi-Agent Orchestration LangGraph vs Temporal vs Foundry & MCP Pruning + OBO Sizer Summary](../../assets/svg/enterprise-agentic-orchestration-langgraph-temporal-foundry-mcp-obo-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | Option A: In-Memory Python Coroutines + All `250` MCP Tool Schemas in Prompt + Shared Service Key | Option B: `LangGraph + Postgres Checkpointer` + All `250` MCP Tools in Prompt | Option C: `Temporal` Durable Event Sourcing + All `250` MCP Tools in Prompt | Option D: **`Temporal / Durable LangGraph` Dehydration + `MIG` Top-8 MCP Tool Pruning (`-93.4%` Schema Tax) + `Entra OBO` Identity Intersection** ✅ |
|---|---|---|---|---|
| **Target Enterprise Agent Scale** | **`50,000` concurrent long-running workflows** (`12` steps/workflow avg, `600 Steps/s` cluster rate, `250` enterprise MCP tools) | Same (persists step checkpoints to Postgres, but still stuffs all `250` MCP schemas into every LLM call) | Same (dehydrates waiting workflows to `0 MB` RAM, but still pays the `6,400`-token schema tax per step) | Same (dehydrates idle state + dynamically retrieves only the `Top-8` relevant MCP schemas in `3.2ms` on `MIG` + mints downscoped per-step `OBO` JWTs) |
| **Per-Step MCP Tool Schema Token Tax** | **`6,400 Tokens / step` ❌** (`76.2%` of input prompt; causes `14.8%` wrong-tool selection) | **`6,400 Tokens / step` ❌** | **`6,400 Tokens / step` ❌** | **Only `420 Tokens / step` ✅ (`-93.4%` tool schema tokens; lifts tool selection accuracy from `85.2%` to `98.6%`!)** |
| **Pod Restart / Timeout Replay Waste** | **`+22.4%` full-workflow token waste ❌** (`80` CPU nodes holding `320 GB` RAM) | `+3.5%` (`32` CPU nodes) | **`0.0%` ✅** (`12` CPU nodes) | **`0.0%` replay waste ✅ + `12` CPU nodes (`-85.0%` orchestrator hosts via state dehydration)** |
| **Cross-Tenant Privilege Escalation (`ASI03`)** | **Critical Risk ❌** (shared god-mode API key) | High Risk ❌ | Medium Risk | **`0.0%` Escalation ✅ (`Effective_Perm = User_ACL ∩ Agent_Scope ∩ Top8_Tools`)** |
| **Fleet Required (`GPU + CPU`) & 3-Yr TCO** | **`112× H200` + `80` CPU (`$9.84M` ❌)** | **`96× H200` + `32` CPU (`$7.97M`)** | **`88× H200` + `12` CPU (`$7.08M`)** | **`40× H200` + `12` CPU (`$3.30M` · Saves `72× H200` & `68` CPU nodes = `$6.54M / -66.4%`!)** |

---

## 2. Core Architectural Deep Dive: Eliminating the `6,400`-Token MCP Schema Tax (`-93.4%`), State Replay Waste & `ASI03` Privilege Abuse

### Q1: Why does attaching `250` enterprise MCP tools directly to an agent blow up GPU demand by `2.8×` (`112` vs. `40` GPUs)?
Stuffing `250` JSON tool schemas (`6,400` tokens/step) into a `12`-step workflow forces the LLM to prefill **`76,800` redundant tool-definition tokens per task** while diluting attention (`85.2%` tool accuracy). Using a **`3.2ms` `BGE-M3` Embedding Router on `Hardware MIG`** to inject only the **`Top-8` candidate MCP tools (`420` tokens/step, `-93.4%`)** lifts tool selection accuracy to **`98.6%`** and cuts LLM GPU demand from `112× H200` to **`40× H200`**.

### Q2: How do `Temporal` State Dehydration and `OAuth 2.0 On-Behalf-Of (OBO)` secure `50,000` concurrent workflows?
1. **Deterministic Event-Sourced Dehydration (`80 ➔ 12` CPU Nodes)**: Persisting `18 KB` step deltas allows workflows waiting on human approval or slow ERP APIs to evict `100%` of their RAM footprint and resume on any pod with `0.0%` LLM replay waste.
2. **Cryptographic `OBO` Permission Intersection (`User_ACL ∩ Agent_Scope`)**: Exchanges the caller's Entra ID token for a 5-minute downscoped JWT bound strictly to the user's ACL and the step's `Top-8` tools (`0.0%` cross-tenant data leakage).

---

## 3. Quantitative Decision Matrix (`50,000` Concurrent Workflows · `600 Steps/s` · `250` MCP Tools)

| Metric | Option A: In-Memory + `250` Tools | Option B: `LangGraph DB` + `250` Tools | Option C: `Temporal` + `250` Tools | Option D: **Durable + `Top-8` MCP Pruning + `OBO`** ✅ |
|---|---|---|---|---|
| **Tool Schema Tokens per Step** | `6,400` ❌ | `6,400` ❌ | `6,400` ❌ | **`420` ✅ (`-93.4%` schema tax)** |
| **Tool Selection Accuracy** | `85.2%` ❌ | `85.2%` ❌ | `85.2%` ❌ | **`98.6%` ✅ (`+13.4 pts`)** |
| **Pod-Eviction LLM Replay Waste** | `+22.4%` ❌ | `+3.5%` | `0.0%` ✅ | **`0.0%` ✅** |
| **Orchestrator CPU Nodes** | `80` nodes (`320 GB` RAM) | `32` nodes | `12` nodes | **`12` nodes ✅ (`-85.0%` hosts)** |
| **Total Fleet & 3-Year TCO** | `112× H200` + `80` CPU (`$9.84M`) | `96× H200` + `32` CPU (`$7.97M`) | `88× H200` + `12` CPU (`$7.08M`) | **`40× H200` + `12` CPU (`$3.30M` · Saves `$6.54M / -66.4%`)** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Dynamically Prune MCP Tool Schemas to `Top-8` (`≤500` Tokens) Before Every Step**: Never pass `>20` raw tool schemas into the LLM prompt.
- [ ] **2. Dehydrate Long-Running Workflows via `Temporal / Durable Task` with Step-Level `Idempotency-Key`s**: Eliminate pod-restart replay waste and prevent duplicate tool side effects.
- [ ] **3. Enforce `OAuth 2.0 On-Behalf-Of (OBO)` Downscoped JWTs (`User_ACL ∩ Agent_Scope`) on All MCP Calls**: Eliminate shared service-account privilege escalation (`OWASP ASI03`).
