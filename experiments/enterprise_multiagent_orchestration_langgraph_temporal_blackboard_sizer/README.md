# Experiment `#767`: Enterprise Multi-Agent Orchestration & Durable Workflow Sizer

Reproducible capacity & 3-year TCO model comparing **Naive Group-Chat $O(N^2)$ Context Broadcast (`96× H200`)**, **Managed Cloud Agent APIs**, and **`Temporal` Durable Execution + `LangGraph / Semantic Kernel` Parallel DAG + Shared Blackboard State Pruning + `70/30` Model Tiering (`8× H200` `32B` Workers + `16× H200` `671B` Planner = `24× H200`)** across `120` concurrent 8-step workflows/s.

## Run

```bash
python experiments/enterprise_multiagent_orchestration_langgraph_temporal_blackboard_sizer/run.py
```
