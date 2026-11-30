# `#675` (Milestone) Enterprise AI Infrastructure Production Incident Postmortem, Tail-Latency Diagnosis & Anti-Fragile Capacity Guardrail Sizer

Reproducible analytical model for **Deliverable `#675` (Milestone)**, quantifying the **6 canonical enterprise AI infrastructure production outage patterns** (`Little's Law Utilization Cliff & Retry Avalanche`, `Colocated Long-Prompt HoL Decode Stall`, `Prefix-Cache Thrashing & 96% HBM Preemption Spiral`, `400G RoCEv2 PFC Pause Storm & ECMP Hash Polarization`, `MoE EP=32 Domain-Shift Hot-Expert Straggler`, and `Shared-NFS 16-Pod Cold-Start Thundering Herd`) and evaluating **4 operational architectures** on a `64× NVIDIA H200 SXM` enterprise fleet.

## Run

```bash
python experiments/enterprise_ai_infra_production_incident_guardrail_sizer/run.py
pytest tests/test_enterprise_ai_infra_production_incident_guardrail_sizer.py
```

## Key Headline Findings (`results.json`)

- **Posture A (`posture_a_naive_unprotected_cluster`)**: `11.4%` stressed Goodput, `640.0ms` P99 TPOT, `6.2 GB/s` RoCEv2 busbw under pause storm, `870s` cold start, `48.6 hours/yr` unplanned outage (`99.445%` availability), **`$776,780/yr`** risk cost.
- **Posture B (`posture_b_2x_brute_force_overprovisioned`)**: Doubling to `128× H200` without architectural guardrails still suffers `18.2 hours/yr` outage and costs **`$1,488,500/yr`**.
- **Posture D (`posture_d_sa_6_pillar_antifragile_guardrails_recommended`)**: 6-Pillar SA Guardrail Stack (`\rho \le 0.78` token admission + retry budget `<=10%`, `PD` disaggregation, `c=1.25` prefix affinity + `512 GB` Host DDR5 L2 KV, RoCEv2 ECN-before-PFC `150KB/600KB < 1,200KB` + `10ms` PFC watchdog, dynamic `EPLB` hot-expert replication `skew <= 1.12x`, and local NVMe + P2P RDMA weight broadcast `11.2s` + `4× H200` warm standby) achieves **`99.4%` stressed Goodput (`8.72x` gain)**, **`31.5ms` P99 TPOT (`-95.1%`)**, **`43.8 GB/s` RoCE busbw (`7.06x`)**, **`0.32 hours/yr` (`99.996%` availability, `-99.3%` downtime)**, and **`$62,480/yr` total risk + guardrail cost (`-92.0%` vs. Posture A, `-95.8%` vs. Posture B)**.
