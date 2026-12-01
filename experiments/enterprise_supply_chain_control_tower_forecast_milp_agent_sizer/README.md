# Experiment #714: Enterprise Supply Chain Control Tower, Demand Forecasting & Autonomous Procurement Agent Selection (`SAP IBP / Blue Yonder` vs `AWS Supply Chain` vs `Neuro-Symbolic Chronos + cuOpt MILP + 8×H200 Agent`)

Reproducible `60M` SKU×DC time-series forecasting (`19.4% → 11.2%` WAPE), GPU `cuOpt / OR-Tools` MILP optimization (`180m → 4.5m` replanning `40.0×` faster, `0.0%` constraint violations, `-44.0%` stockouts), and 3-year TCO (`$7.80M → $1.84M`, `-76.4%`) model.

```bash
python experiments/enterprise_supply_chain_control_tower_forecast_milp_agent_sizer/run.py
```
