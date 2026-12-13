# Experiment `#929`: Enterprise LLM Benchmarking (`AIPerf / GenAI-Perf / GuideLLM`), Poisson Arrival & `Goodput` Pareto Sizer (`#544` H5)

Reproducible analytical model exposing the three vendor "vanity benchmark" traps (Closed-Loop Fixed Concurrency, `100%` Fake Prefix Cache Hit on identical dummy prompts, and Uniform `128/128` lengths causing `41.2%` production Goodput collapse) and sizing at the `82%` `AIPerf / GuideLLM` Open-Loop Poisson Goodput Pareto Knee (`99.6%` SLA compliance, `64 → 28× H200`, saving `$2.59M / -56.2%`).

```bash
python experiments/enterprise_llm_benchmarking_aiperf_guidellm_poisson_goodput_pareto_929/run.py
```
