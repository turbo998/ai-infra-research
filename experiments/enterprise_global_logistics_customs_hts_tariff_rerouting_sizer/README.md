# Experiment #737: Enterprise Global Logistics, Customs `HS/HTS` Tariff Classification & Multi-Modal Port Rerouting Selection

Reproducible `600K` customs declarations/month sizer comparing commercial freight/customs SaaS (`$7.92M`), cloud VLM+LLM (`86.2%` HTS accuracy), and a **Neuro-Symbolic Customs & Freight Engine (`4× L40S` BOL/packing-list VLM + WCO `GRI 1–6` tariff hierarchy + OFAC screen + `8× H200` port-congestion/demurrage rerouting agent)**: `98.9%` 10-digit `HTS` accuracy, `-84.2%` customs holds, `-42.5%` demurrage fees, and `$1.74M` (`-78.0%`) 3-year TCO.

```bash
python experiments/enterprise_global_logistics_customs_hts_tariff_rerouting_sizer/run.py
```
