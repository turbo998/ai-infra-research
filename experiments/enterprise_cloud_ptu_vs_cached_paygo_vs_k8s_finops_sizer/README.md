# Enterprise Cloud Token FinOps: Provisioned Throughput (`Azure Foundry PTU / AWS Bedrock / Alibaba Bailian`) Normalized `TPM` Formula (`W_out = 4.0×`), `P65 PTU + PAYGO Burst Spillover` & `AKS/K8s` Break-Even Sizer (`#671`)

Reproducible analytical model quantifying why `18B tokens/month` enterprise workloads (`4:1` Input:Output, `75%` shared prefix, `3.4×` peak-to-average ratio) overpay when using uncached PAYGO (`$86,400/mo`) or `100%`-peak PTU (`380 PTUs = $98,800/mo`, `68%` idle), how **Normalized PTU Sizing (`W_out = 4.0×` output weight + `75%` prompt cache discount) paired with `P65 Base PTU (110 PTUs) + Cached PAYGO Burst Spillover` via AI Gateway (`Azure APIM / Envoy / LiteLLM`)** cuts cloud spend by **`62.8%` (`$36,800/mo`, `0.0%` HTTP 429)**, and when **`Self-Hosted AKS/K8s (8× H200 + vLLM/SGLang) + Cloud Burst`** reduces monthly TCO by **`72.0%` (`$24,200/mo`, `$1.34/1M`)**.

```bash
python experiments/enterprise_cloud_ptu_vs_cached_paygo_vs_k8s_finops_sizer/run.py
pytest tests/test_enterprise_cloud_ptu_vs_cached_paygo_vs_k8s_finops_sizer.py -q
```
