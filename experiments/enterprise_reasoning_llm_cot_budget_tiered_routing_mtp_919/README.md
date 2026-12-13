# Experiment `#919`: Enterprise Reasoning LLM (`<think>`) Token Budget, `65/25/10` Tiered Routing & Native `MTP` Sizer (`#534` H5)

Reproducible analytical model comparing Unbounded `<think>` Reasoning (`2,800` output tokens, `30.4s` E2EL, `9,120` active sequences, `18.5%` truncated empty answers, `128× H200`, `$9.22M`) against `65/25/10` Complexity Routing (`/no_think` vs. `1K` vs. `4K` CoT) + Logit `</think>` Soft-Closing + Native `MTP` (`635` weighted tokens `-77.3%`, `5.8ms` TPOT, `1,170` active sequences, `0.0%` empty answers, `28× H200`, `$2.02M`, saving `$7.20M / -78.1%`).

```bash
python experiments/enterprise_reasoning_llm_cot_budget_tiered_routing_mtp_919/run.py
```
