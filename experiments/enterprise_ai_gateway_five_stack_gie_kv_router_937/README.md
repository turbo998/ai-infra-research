# Experiment `#937`: Enterprise AI Gateway Five-Stack Selection (`APIM / Envoy GIE / LiteLLM / Kong / Higress`) & KV-Aware Router Sizer

Reproducible analytical model for `#937` (`#552` H5 Lab): evaluates 8-replica Round-Robin prefix cache decay (`21.5%`) vs. `Envoy AI Gateway + K8s GIE` (`88.2%` hit, `+0.8ms` C++ SSE jitter) and `2× L40S` dual-gate semantic caching (`28.0%` hit, `0.0%` entity leak, saving `$2.55M`).

```powershell
python experiments\enterprise_ai_gateway_five_stack_gie_kv_router_937\run.py
python -m unittest tests\test_enterprise_ai_gateway_five_stack_gie_kv_router_937.py
```
