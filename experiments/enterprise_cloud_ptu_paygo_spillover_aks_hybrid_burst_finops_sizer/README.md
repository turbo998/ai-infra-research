# Experiment #848: Enterprise Cloud PTU vs. Serverless PAYGO vs. Self-Hosted AKS Hybrid P80/P20 Spillover FinOps Sizer

Reproduces the quantitative metrics for Guide `#848` (`enterprise-cloud-ptu-paygo-spillover-aks-hybrid-burst-finops-sizer-faq.md`):
- **P80 Base Capacity (`24× H200` / `200` PTUs) + P20 Serverless PAYGO Spillover (`600 QPS` Peak, `4.5×` Peak-to-Average Ratio)**: Because the top 20% of diurnal peak height represents only **`6.8%` of total monthly token volume**, overflowing spikes to Serverless PAYGO via `Azure APIM / Envoy` eliminates **`62.5%` of dedicated GPU/PTU over-provisioning (`64 → 24× H200`)** with **`0.0%` HTTP 429 rate-limit errors**.
- **3-Year TCO Impact**: Cuts total 3-year spend from `$4.61M` (100% Peak Reserved) or `$5.84M` (100% Pure PAYGO) down to **`$1.98M` (`$1.73M` base + `$0.25M` burst), saving `$2.63M–$3.86M` (`-57.0%` to `-66.1%`)**.
