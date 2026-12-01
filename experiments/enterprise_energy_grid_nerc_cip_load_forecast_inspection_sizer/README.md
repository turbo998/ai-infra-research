# Experiment #723: Enterprise Energy, Power Grid Dispatch, Renewable Load Forecasting & Field Asset Inspection Selection (`NERC-CIP`)

Reproducible `2,400`-substation, `80,000 km` transmission grid AI sizer comparing commercial utility APM SaaS (`$6.90M`), cloud IoT VLM (`$5.42M`), and an **Edge-Cloud `NERC-CIP` Isolated Architecture (`94%` substation edge keyframe drop + `4× L40S` thermal/insulator vision & Spatio-Temporal Load GNN `1.8% MAPE` + `8× H200` `AC-OPF` & maintenance work-order agent)**: `-38.4%` forced outage `SAIDI`, `96.8%` defect F1, and `$1.64M` (`-76.2%`) 3-year TCO.

```bash
python experiments/enterprise_energy_grid_nerc_cip_load_forecast_inspection_sizer/run.py
```
