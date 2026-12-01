# Experiment #730 (Historic Milestone): Enterprise 2026–2027 Next-Gen AI Infrastructure & GPU Generational Selection (`Hopper H200` vs `Blackwell Ultra B300 288GB NVFP4` vs `AMD MI355X 288GB MXFP4` vs `70/30 Generational Hybrid`)

Reproducible generational GPU sizer (`732` bilingual guides, `345` H5 labs) showing how a **`70/30` Generational Hybrid Fleet (Air-Cooled `H200` Prefill/KV-Tier + Cold-Plate DLC `B300 / MI355X 288GB` `NVFP4/MXFP4` Decode Pool)** slashes `$/1M Goodput Tokens` by **`3.0×` (`$0.042 → $0.014/1M`)** while avoiding `$4.20M` in premature legacy data-center liquid-cooling retrofits.

```bash
python experiments/enterprise_milestone_730_h200_b300_mi355x_rubin_generational_tco_sizer/run.py
```
