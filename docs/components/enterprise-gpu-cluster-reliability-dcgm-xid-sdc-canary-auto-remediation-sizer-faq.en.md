# Enterprise GPU Cluster Reliability, Xid/ECC Auto-Remediation & Silent Data Corruption (SDC) Canary Sizer

> **Target Audience**: **Cloud & AI Solution Architects and AI Infrastructure SRE Leads** operating `256+ GPU` production inference clusters. This guide compares **reactive manual remediation (`1,920s / 32-minute` MTTR, `100%` undetected Tensor Core Silent Data Corruption [`SDC`], and `32× H200` = `$2.30M` in spare fault-tolerance headroom) vs. an Automated 3-Stage Self-Healing Pipeline (`DCGM + Node Problem Detector [NPD] 200ms Readiness Drain + Every-60s Deterministic Greedy-Seed Logits Hash SDC Canary + 10.0s vLLM DRAM Warm Standby Promotion [#878]`)**, accelerating fault recovery **`192×` (`1,920s → 10.0s`)**, catching **`100%` of silent math corruptions**, and shrinking the spare headroom pool from `32× H200` (`$2.30M`) to **`8× H200` (`$0.58M`, saving `$1.72M / -74.8%`)**.
> - **中文伴侣版本 (Chinese Companion)**: [企业级智算集群高可靠运维、Xid/ECC 自动隔离与静默数据损坏（SDC）拦截选型指南](./enterprise-gpu-cluster-reliability-dcgm-xid-sdc-canary-auto-remediation-sizer-faq.md)
> - **Interactive H5 Learning Lab (`#501`)**: [gpu-cluster-reliability-dcgm-xid-sdc-auto-remediation-lab.html](../h5/gpu-cluster-reliability-dcgm-xid-sdc-auto-remediation-lab.html)
> - **Standalone HTML Sizer**: [enterprise-gpu-cluster-reliability-dcgm-xid-sdc-canary-auto-remediation-sizer.html](../reports/enterprise-gpu-cluster-reliability-dcgm-xid-sdc-canary-auto-remediation-sizer.html)
> - **7-Card 4:5 Visual Deck**: [enterprise-gpu-cluster-reliability-dcgm-xid-sdc-canary-auto-remediation-sizer-cards.html](../reports/enterprise-gpu-cluster-reliability-dcgm-xid-sdc-canary-auto-remediation-sizer-cards.html)

![Enterprise GPU Cluster Reliability & SDC Canary Summary](../../assets/svg/enterprise-gpu-cluster-reliability-dcgm-xid-sdc-canary-auto-remediation-sizer-faq-summary.svg)

---

## 1. Executive Summary (`256× H200` Production Serving Cluster · `99.995%` Reliability Target)

| Metric | ⛔ Anti-Pattern: Shallow HTTP `/health` + Manual On-Call Ops | ☁️ Option A: Reactive `Xid` Pod Restart Only | ✅ Option B (Recommended): `DCGM Drain + 60s Logits SDC Canary + 10s DRAM Standby Healing` | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Mean Time to Recovery (`MTTR`)** | `1,920.0 s` (`32.0 min` manual triage & drain) | `180.0 s` | **`10.0 s` (`200ms` Envoy drain + `2.4s` Host DRAM standby wake-up)** | **`192×` faster recovery** |
| **Silent Data Corruption (`SDC`) Catch Rate** | `0.0%` (Corrupted Tensor Core math goes unnoticed) | `0.0%` | **`100.0%` (Every-60s deterministic `seed=42` top-5 logprob verification)** | **Zero silent math corruption** |
| **Black-Hole Traffic Drain Time** | `15–30 min` (`FastAPI` returns `200 OK` while GPU hangs) | `30–60 s` | **`<200 ms` (`DCGM` `Xid 48/63/74/79/94` trips readiness probe immediately)** | **Eliminates black-hole timeouts** |
| **Required Spare Headroom Fleet & 3-Yr TCO** | `32× H200` (**`$2.30M`**) | `16× H200` (`$1.15M`) | **`8× H200` (`$0.58M`)** | **Saves `$1.72M` (`-74.8%`)** |

---

## 2. Production Landing Checklist

- [ ] **Hardware-Backed Readiness Probe (`DCGM` + `NPD`)**: Wire Kubernetes readiness probes to `dcgm-exporter` so `Xid 48/63/74/79/94`, `ROW_REMAP_FAILURE`, or `PCIe AER` faults drain traffic from Envoy within `200ms` and auto-cordon the node;
- [ ] **Every-60s Deterministic Logits `SDC` Canary**: Because Tensor Core ALUs are not covered by HBM ECC, send a 32-token golden prompt (`temperature=0, seed=42`) to every replica every `60s` and cordon any replica whose top-5 logprobs drift by `>1e-3`;
- [ ] **10-Second Warm Standby Promotion**: Wake a pre-staged `vLLM Sleep-Mode Level-1` replica (`#878`) in `2.4s` to restore full serving capacity within `10.0s` while running `dcgmi diag -r 3` offline on the quarantined node.
