# Experiment `#948`: Cloud AI Flagship VM SKUs (`Azure ND GB200 v6 / ND H200 v5` vs. `AWS P5en / P6`) vs. Managed MaaS (`PTU / GSU / MU`) Sizer

Reproducible analytical model for `#948` (`#563` H5 Lab): compares `144× H100` VMs (`$9.92M`, `$0.068/1M`), `80× H200` VMs (`$6.30M`, `$0.043/1M`, saving `$3.62M`), and `36× GB200 NVL72` VMs (`$3.62M`, `$0.019/1M`, saving `$6.30M / -63.5%`) at `1,000 QPS` on `671B MoE`.

```powershell
python experiments\enterprise_azure_nd_gb200_h200_aws_p5e_maas_ptu_tco_948\run.py
python -m unittest tests\test_enterprise_azure_nd_gb200_h200_aws_p5e_maas_ptu_tco_948.py
```
