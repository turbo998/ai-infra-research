# Experiment `#789`: Enterprise Agent Code & Tool Execution Sandbox (`Firecracker / Kata CoW MicroVM` vs. `E2B / Modal`) Sizer

Reproducible spawn latency, Copy-on-Write (`CoW`) memory density, and 3-year TCO model across `5,000` concurrent hardware-isolated agent sandboxes (`400` spawns/s) comparing **Commercial Cloud Sandbox SaaS (`$5.184M`)**, **Unshared Cold-Boot VMs (`2,800ms`, `160` CPU nodes, `$2.88M`)**, and **`Firecracker / Kata Containers` with Pre-Imported `CoW` Memory Snapshots (`110ms` spawn, `280 MB` dirty delta RAM/VM, `24` CPU nodes, `$0.432M`, saving `$4.752M / -91.7%`)**.

## Run

```bash
python experiments/enterprise_agent_sandbox_firecracker_kata_gvisor_e2b_microvm_sizer/run.py
```
