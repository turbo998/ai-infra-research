# Experiment `#917`: Enterprise AI Gateway Five-Stack Selection (`APIM / Envoy GIE / LiteLLM / Kong / Higress`) & KV-Aware Routing Sizer (`#532` H5)

Reproducible analytical model comparing Naive Round-Robin L7 Proxy (`21.5%` prefix hit, `+18.5ms` SSE jitter, `64× H200`, `$4.61M`) against `Azure APIM + Envoy AI Gateway (K8s GIE KV-Aware EPP) + 2×L40S Dual-Gate Semantic Cache` (`88.2%` prefix hit, `+0.8ms` SSE jitter, `28.0%` zero-leak semantic cache offload, `28× H200 + 2× L40S`, `$2.06M`, saving `$2.55M / -55.3%` at `1,500 QPS`).

```bash
python experiments/enterprise_ai_gateway_apim_envoy_gie_litellm_kong_higress_917/run.py
```
