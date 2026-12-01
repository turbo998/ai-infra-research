# Experiment #731: Enterprise Automotive `0.4%` Shadow-Mode Corner-Case Funnel, In-Cabin `<220ms` Cockpit SLM & `ISO 21448 (SOTIF)` Selection

Reproducible `500,000`-vehicle (`150 PB/month` raw sensor stream → `0.6 PB/month` `0.4%` shadow-mode upload `-99.6%`) automotive sizer comparing commercial Tier-1 cloud cockpit/upload suites (`$14.40M`), cloud mobility suites (`$9.84M`), and an **Edge-Cloud Automotive Stack (In-Vehicle `Orin/Thor` `7B-INT4` cockpit SLM `185ms P99` with `100%` offline tunnel availability + `0.4%` SigLIP/disagreement trigger + `32× H200` 4D occupancy teacher auto-labeling at `$0.012/clip`)**: `$1.96M` (`-86.4%`) 3-year TCO.

```bash
python experiments/enterprise_automotive_adas_funnel_cockpit_slm_sotif_sizer/run.py
```
