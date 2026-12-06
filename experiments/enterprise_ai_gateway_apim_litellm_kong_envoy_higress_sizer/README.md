# Experiment `#783`: Enterprise AI Gateway (`Azure APIM` vs. `LiteLLM` vs. `Kong` vs. `Envoy AI Gateway / Higress`) Sizer

Reproducible capacity & 3-year TCO model across `1,500 QPS` enterprise ingress comparing **Legacy Round-Robin L7 Proxy (`0%` semantic hit, `56.2%` backend prefix hit, `64× H200`, `$5.04M`)** against **`Envoy AI Gateway / Higress` (`+0.8ms` jitter) + `2× L40S` Entity-Verified Semantic Cache (`28.5%` hit in `11ms`, `0.0%` poisoning) + K8s `GIE` KV-Aware Routing (`87.6%` backend prefix hit, `32× H200`, `$2.553M`)**.

## Run

```bash
python experiments/enterprise_ai_gateway_apim_litellm_kong_envoy_higress_sizer/run.py
```
