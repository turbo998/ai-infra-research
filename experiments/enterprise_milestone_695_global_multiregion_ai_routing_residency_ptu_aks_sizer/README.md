# Experiment `#695` (Milestone): Global Multi-Region (`US / EU / APAC`) AI Inference Routing, Follow-the-Sun `PTU & AKS` Sharing, `GDPR DataZone` Residency & `1.2s` Warm-Cache Failover Sizer

Reproducible analytical model for global multi-region enterprise AI infrastructure sizing across `US-East (160 QPS)`, `EU-Central (120 QPS)`, and `APAC-Tokyo (100 QPS)`.

## Run & Verify

```bash
python experiments/enterprise_milestone_695_global_multiregion_ai_routing_residency_ptu_aks_sizer/run.py
python -m unittest tests/test_enterprise_milestone_695_global_multiregion_ai_routing_residency_ptu_aks_sizer.py
```

## Key Quantitative Outputs (`results.json`)

- **Follow-the-Sun Superposition Gain (`1.77×`)**: Sum of regional peaks is `380.0 QPS`, whereas simultaneous global peak is **`215.0 QPS`**.
- **Warm-Cache Failover (`48 KB/min` Top-500 Prefix Token-ID Manifest)**: Eliminates the `4.0×` cold-prefill tsunami during regional failover, retaining **`72.4%` prefix hit rate** on the standby region and slashing failover `P99 TTFT` from `3,180 ms` to **`410 ms` (`7.76×` faster, `1.2s` RTO)**.
- **Fleet & 3-Year TCO Reduction**: Cuts global fleet from `96× H200` (`Scheme A` isolated regional silos) to **`52× H200` (`22 US + 16 EU + 14 APAC`, `-45.8%` GPUs, `0.0%` GDPR violations, saving `$2,870,736` vs. silos and `$3,447,312` vs. `760` regional PTUs)**.
