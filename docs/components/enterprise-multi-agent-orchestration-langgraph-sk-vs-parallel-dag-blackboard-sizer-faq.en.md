# Enterprise Multi-Agent Orchestration Selection: LangGraph / Microsoft Agent Framework vs. Sequential Chat Broadcast Sizer

> **Target Audience**: **Cloud & AI Solution Architects** designing multi-agent credit underwriting, supply-chain root-cause analysis, and automated research workflows. This guide compares **sequential full-history `GroupChat` broadcast (`O(N^2)` context bloat across `6` serial `70B` agents) vs. production graph orchestration (`LangGraph StateGraph`, `Microsoft Agent Framework [Semantic Kernel + AutoGen]`, `CrewAI`) using Parallel DAG Fan-Out + Scoped Typed Blackboard State + Heterogeneous `8×L40S` Workers + `16×H200` Planner/Synthesizer**, proving why sequential full-history broadcast consumes `96,000` tokens/workflow, takes `14.8s`, and burns `80× H200` GPUs (`$5.76M`), whereas **scoped blackboard state passing (`-76.0%` tokens to `23,000`) + `4-branch` parallel worker execution on `8× L40S`** speeds up end-to-end latency **`5.1×` (`14.8s → 2.9s`)** and cuts 3-year GPU TCO to **`$1.35M` (saving `$4.41M / -76.6%`)**.
> - **中文伴侣版本 (Chinese Companion)**: [企业级多智能体编排框架与并行 DAG 图执行选型指南](./enterprise-multi-agent-orchestration-langgraph-sk-vs-parallel-dag-blackboard-sizer-faq.md)
> - **Interactive H5 Learning Lab (`#486`)**: [multi-agent-orchestration-langgraph-sk-parallel-dag-lab.html](../h5/multi-agent-orchestration-langgraph-sk-parallel-dag-lab.html)
> - **Standalone HTML Sizer**: [enterprise-multi-agent-orchestration-langgraph-sk-vs-parallel-dag-blackboard-sizer.html](../reports/enterprise-multi-agent-orchestration-langgraph-sk-vs-parallel-dag-blackboard-sizer.html)
> - **7-Card 4:5 Visual Deck**: [enterprise-multi-agent-orchestration-langgraph-sk-vs-parallel-dag-blackboard-sizer-cards.html](../reports/enterprise-multi-agent-orchestration-langgraph-sk-vs-parallel-dag-blackboard-sizer-cards.html)

![Enterprise Multi-Agent Orchestration Architecture Summary](../../assets/svg/enterprise-multi-agent-orchestration-langgraph-sk-vs-parallel-dag-blackboard-sizer-faq-summary.svg)

---

## 1. Executive Summary (`180 Workflows/s` · `6` Specialist Sub-Agents per Enterprise Workflow)

| Metric | ⛔ Anti-Pattern: Sequential `GroupChat` Full-History Broadcast on `70B` | ☁️ Option A: Managed Cloud Agent Services | ✅ Option B (Recommended): `LangGraph / MAF Parallel DAG + Scoped Blackboard + 8×L40S + 16×H200` | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Cumulative Prompt Tokens / Workflow** | `96,000 tokens` ($O(N^2)$ chat history broadcast) | `35,000–55,000 tokens` | **`23,000 tokens` (Scoped input slice + `<300`-token structured JSON output)** | **`-76.0%` token bloat** |
| **End-to-End Workflow Latency** | `14.8 s` (6 serial turns: $\sum T_i$) | `4.5 s` | **`2.9 s` (4 parallel worker branches: $T_{\text{plan}} + \max(T_{1..4}) + T_{\text{synth}}$)** | **`5.10×` faster E2E** |
| **Model & GPU Tiering** | All 6 agents on `70B/671B` (`80× H200`) | Cloud per-token billing | **`16× H200 (70B/671B)` Planner/Synth + `8× L40S (14B-FP8)` Workers** | **`-80.0%` H200 GPUs** |
| **3-Year GPU TCO** | **`$5.76M`** (`80× H200`) | Usage-based | **`$1.35M`** (`$1.15M H200` + `$0.20M L40S`) | **Saves `$4.41M` (`-76.6%`)** |

---

## 2. Production Landing Checklist

- [ ] **Scoped Typed Blackboard State**: Replace full-history chat broadcasting with `LangGraph StateGraph` or `Microsoft Agent Framework` typed state channels so each sub-agent receives only its required parameters and returns a `<300`-token structured JSON payload;
- [ ] **Parallel DAG Fan-Out**: Execute independent data-gathering sub-agents concurrently (`max(T_1..T_4)` instead of `sum(T_1..T_4)`);
- [ ] **Planner (`H200`) vs. Worker (`L40S`) Tiering**: Run narrow extraction/tool sub-agents on `8× L40S` (`Qwen2.5-14B-FP8`) and reserve `16× H200` (`70B/671B`) for top-level planning and synthesis.
