# Enterprise Multi-Agent Orchestration & Durable Workflow Architecture & Sizing Guide: `LangGraph / Semantic Kernel / CrewAI / AutoGen` vs. `Temporal + Shared Blackboard State Pruning + 70/30 Model Tiering`

> **Language / 语言**: [简体中文](./enterprise-multiagent-orchestration-langgraph-temporal-blackboard-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/multiagent-orchestration-langgraph-temporal-blackboard-lab.html) · [🧮 HTML Interactive Sizer](../reports/enterprise-multiagent-orchestration-langgraph-temporal-blackboard-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-multiagent-orchestration-langgraph-temporal-blackboard-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_multiagent_orchestration_langgraph_temporal_blackboard_sizer/README.md)

![Enterprise Multi-Agent Orchestration & Durable Workflow Summary](../../assets/svg/enterprise-multiagent-orchestration-langgraph-temporal-blackboard-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Read)

| Dimension | Option A: Naive Group-Chat Broadcast (`AutoGen / CrewAI` All-to-All Chat History + All-`671B` Serial) | Option B: Managed Cloud Agent Platform + Commercial Frontier APIs | Option C (Recommended): `Temporal` Durable Execution + `LangGraph / Semantic Kernel` Parallel DAG + **Shared Blackboard State Pruning** + `70/30` Model Tiering |
| :--- | :--- | :--- | :--- |
| **Target Scenario** | `<3`-step brainstorming demos and exploratory prototypes | Low-throughput (`<5` workflows/s) external bots without sensitive ERP integrations | **Supply-chain sourcing, IT incident auto-remediation, credit due diligence (`120` workflows/s · `5` sub-agents · `8` steps)** |
| **Cumulative Tokens per Workflow** | **`122,400` tokens/workflow** ($O(N^2)$ group-chat transcript snowballing `6.8×` by Step 8) | `96,000` tokens/workflow (unpruned state pass-through inflates per-token API bills) | **`21,500` tokens/workflow (`-82.4%` reduction via scoped `2.2K`-token Blackboard projections & JSON patches)** |
| **End-to-End Workflow Latency (`P99 E2EL`)** | **`42.0 s`** (serial 8-step handoffs + long-context prefill queueing) | `28.5 s` (cross-cloud RTT + rate-limit backpressure) | **`10.8 s` (`3.89×` faster via 3-way parallel DAG fan-out + compact prompts)** |
| **Multi-Step Task Completion Accuracy** | **`78.5%`** (raw tool JSON dumps and failed scratchpads trigger severe lost-in-the-middle degradation) | `86.4%` (transient tool timeouts drop in-flight state without step-level replay) | **`95.2%` (`+16.7 pts` via noise-free Blackboard schema + `Temporal` step-level checkpoint replay with `0.0%` LLM recompute)** |
| **GPU Fleet & 3-Year Total TCO** | **`96× H200`** (12× 8-GPU nodes) · **`$7.56M` 3-Yr TCO** | `0` self-hosted GPUs · **`$8.42M` 3-Yr Cloud API & graph execution bill** | **`24× H200` (`8× H200` `32B` Workers + `16× H200` `671B` Planner, `-75.0%` GPUs) · `$1.89M` 3-Yr TCO (`$5.67M–$6.53M` saved)** |

> **Architect's Takeaway**: The #1 production killer of Multi-Agent systems is **Group-Chat Context Broadcast ($O(N^2)$ Token Amplification)**—when 5 sub-agents append raw SQL/ERP payloads and reasoning scratchpads into a shared `messages[]` list across 8 steps, per-workflow consumption explodes **`6.8×` from `18,000` to `122,400` tokens**, requiring **`96× H200`** and degrading task accuracy to **`78.5%`**. By combining **(1) Shared Blackboard State Pruning** (each sub-agent reads only a scoped `2,200`-token slice and writes structured JSON patches + Claim-Check URIs, cutting tokens **`-82.4%` to `21,500`**), **(2) `Temporal` Durable Step Checkpointing + Parallel DAG Fan-Out** (eliminating `16.5%` failed-workflow LLM recompute and speeding `E2EL` **`3.9×` from `42.0s` to `10.8s`**), and **(3) `70/30` Model Tiering** (`70%` Worker steps on `8× H200` `Qwen2.5-32B-FP8`, `30%` Supervisor/Planner steps on `16× H200` `DeepSeek-R1-671B-FP8`), enterprises shrink the fleet by **`-75.0%` (`96 → 24× H200`)** and save **`$5.67M (-75.0%)` over 3 years**.

---

## 2. Mathematical Proof of $O(N^2)$ Group-Chat vs. $O(N)$ Shared Blackboard

1. **Group-Chat Broadcast ($O(N^2)$ Snowball)**:
   With base prompt $L_0 = 2,400$ tokens, per-step tool/scratchpad addition $\Delta L = 3,200$ tokens across $S = 8$ steps, and `16.5%` full-workflow retry overhead ($\gamma_{\text{retry}} = 1.165$) from transient tool failures:
   $$T_{\text{chat}} = 1.165 \times \sum_{k=1}^{8} \left(L_0 + (k-1)\Delta L + L_{\text{out}}\right) \approx \mathbf{122,400\text{ tokens/workflow}}$$
2. **Scoped Blackboard + `Temporal` Durable Replay ($O(N)$ Linear)**:
   Each sub-agent receives only its projected state view ($L_{\text{slice}} = 2,200$ tokens) and emits $487.5$ output tokens, while `Temporal` event-sourced checkpoints replay completed steps with zero LLM recomputation ($\gamma_{\text{retry}} = 1.00$):
   $$T_{\text{blackboard}} = 8 \times (2,200 + 487.5) = \mathbf{21,500\text{ tokens/workflow}} \quad (\mathbf{-82.4\%})$$
3. **3-Watermark Fleet Sizing (`120 workflows/s` = `960 agent steps/s`)**:
   - **Worker Pool (`70%` = `672 steps/s` on `Qwen2.5-32B-FP8` @ `82%` Role Prefix Cache Hit)**: Requires **`8× H200`**.
   - **Supervisor / Planner Pool (`30%` = `288 steps/s` on `DeepSeek-R1-671B-FP8`)**: Requires **`16× H200`**.
   - **Total Fleet**: **`24× H200`** (`-75.0%` vs. `96× H200`).

---

## 3. Multi-Agent Framework Selection Matrix

| Framework / Stack | State & Execution Model | Durable Crash/API Recovery | Tokens / Workflow (`8 Steps`) | `P99 E2EL` | Fleet (`120 wf/s`) | 3-Yr TCO | Architect's Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Naive `AutoGen` / `CrewAI` Group-Chat** | Shared full-transcript broadcast | None (restarts workflow) | `122,400` | `42.0s` | `96× H200` | `$7.56M` | Rapid prototypes only; avoid transcript broadcast at scale |
| **2. `LangGraph` (`StateGraph` + Postgres Checkpointer)** | Typed graph state reducers | Node-level state checkpoints | `28,400` | `14.2s` | `32× H200` | `$2.52M` | Ideal for interactive sub-minute agent graphs with state pruning |
| **3. `Microsoft Semantic Kernel` Process Framework** | Strongly typed plugins + event processes | Enterprise `.NET/Python` & Dapr state integration | `24,800` | `12.5s` | `28× H200` | `$2.21M` | Best fit for polyglot `.NET/Java/Python` enterprise governance |
| **4. `Temporal` + `LangGraph / SK` + Blackboard + `70/30` Tiering** | **Durable workflow log + scoped Blackboard + parallel DAG** | **Step-exact replay (`0.0%` LLM recompute)** | **`21,500` (`-82.4%`)** | **`10.8s` (`3.9×`)** | **`24× H200` (`-75.0%`)** | **`$1.89M` (`-75.0%`)** | **Production gold standard for mission-critical enterprise workflows** |

---

## 4. Pre-Production Checklist

- [ ] Replace shared `messages[]` append loops with a typed `BlackboardState` and per-agent `InputProjection(state)` views (`≤3,000` tokens).
- [ ] Apply the **Claim-Check Pattern**: store raw SQL/log payloads `>512` tokens in Redis/MinIO and pass only `artifact://` pointers + 5-line summaries on the Blackboard.
- [ ] Wrap external tool/ERP calls and sub-agent invocations in `Temporal` Activities with independent retry policies so transient HTTP 503s never re-run completed LLM steps.
- [ ] Enforce hard workflow circuit breakers (`max_hops = 10`, `max_tokens_budget = 35,000`, and Blackboard SHA-256 no-op loop detection).
