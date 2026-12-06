# Reproducible Model: K8s Kueue TAS vs. Slurm & Hardware MIG/MPS GPU Sharing Sizer (#793)

- **Chinese FAQ**: [`../../docs/components/enterprise-k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-sizer-faq.md`](../../docs/components/enterprise-k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-sizer-faq.md)
- **English FAQ**: [`../../docs/components/enterprise-k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-sizer-faq.en.md`](../../docs/components/enterprise-k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-sizer-faq.en.md)
- **Interactive H5 Study Lab**: [`../../docs/h5/k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-lab.html`](../../docs/h5/k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-lab.html)
- **Standalone Sizer**: [`../../docs/reports/enterprise-k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-sizer.html`](../../docs/reports/enterprise-k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-sizer.html)
- **7-Card Deck**: [`../../docs/reports/enterprise-k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-sizer-cards.html`](../../docs/reports/enterprise-k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-sizer-cards.html)

## Reproduce
```bash
python experiments/enterprise_k8s_kueue_tas_slurm_mig_mps_gpu_sharing_scheduler_sizer/run.py
python -m unittest tests/test_enterprise_k8s_kueue_tas_slurm_mig_mps_gpu_sharing_scheduler_sizer.py
```
