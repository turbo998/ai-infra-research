# Experiment `#951`: Enterprise GPU Cluster Orchestration (`K8s Kueue TAS + DRA` vs. `Slurm`) & GPU Sharing (`MIG` vs. `MPS` vs. `HAMi`) Sizer

Reproducible analytical model for `#951` (`#566` H5 Lab): evaluates consolidating `28` small models onto `4× H200` (`28 × 1g.18gb` Hardware MIG instances with `0.0%` fault blast radius) and unifying serving + nighttime training via `K8s Kueue Cohort` (`144 → 68× H200`, saving `-$5.47M / -52.8%`).

```powershell
python experiments\enterprise_k8s_kueue_dra_slurm_mig_mps_hami_sharing_951\run.py
python -m unittest tests\test_enterprise_k8s_kueue_dra_slurm_mig_mps_hami_sharing_951.py
```
