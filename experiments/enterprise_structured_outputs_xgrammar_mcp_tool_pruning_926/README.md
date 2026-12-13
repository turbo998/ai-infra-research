# Experiment `#926`: Enterprise Structured Outputs (`XGrammar / llguidance`) & `Top-6` MCP Tool Pruning Sizer (`#541` H5)

Reproducible analytical model comparing Full 160-Tool Schema Stuffing (`24,000` tokens, `76.0%` tool accuracy, `14.2%` JSON retry rate, `64× H200`, `$4.61M`) against `4× L40S Top-6 Semantic Tool Pruning` (`900` tokens `-96.2%`, `96.4%` accuracy via `Role-at-Tail`) + `XGrammar / llguidance` Zero-Overhead Bitmask Decoding (`0.0%` JSON failure, `0.08ms` exposed overhead, `16× H200 + 4× L40S`, `$1.25M`, saving `$3.36M / -72.9%` at `800 QPS`).

```bash
python experiments/enterprise_structured_outputs_xgrammar_mcp_tool_pruning_926/run.py
```
