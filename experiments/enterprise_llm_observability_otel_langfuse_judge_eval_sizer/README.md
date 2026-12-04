# Experiment `#768`: Enterprise LLM Observability, OpenTelemetry GenAI & Automated Judge Evaluation Sizer

Reproducible capacity & 3-year TCO model comparing **Commercial SaaS Trace Billing + `100%` Daytime Online `70B` Judge (`32× H200`)** against **Async `OpenTelemetry GenAI` + `Langfuse v3 / Phoenix` on `ClickHouse` (`12.4× ZSTD` Compression) + `2× L40S` 100% Online Faithfulness Screener + `5%` Stratified Nighttime Idle `H200` Judge (`0` Dedicated H200s)** across `1,000 QPS` (`2.59B` traces/month).

## Run

```bash
python experiments/enterprise_llm_observability_otel_langfuse_judge_eval_sizer/run.py
```
