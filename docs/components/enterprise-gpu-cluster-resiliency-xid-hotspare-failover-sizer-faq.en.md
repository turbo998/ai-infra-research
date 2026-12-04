# Enterprise GPU Cluster Resiliency, XID Fault Isolation, `N+1` Warm Standby & Token-Offset Stream Resume Sizing Guide: `Passive Reboot (42m MTTR)` vs. `1+1 Full Duplication` vs. `200ms DCGM Probe + 3.2s N+1 Warm Promotion (99.992% SLA)`

> **Language / 语言**: [简体中文](./enterprise-gpu-cluster-resiliency-xid-hotspare-failover-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/gpu-cluster-resiliency-xid-hotspare-failover-lab.html) · [🧮 HTML Interactive Sizer](../reports/enterprise-gpu-cluster-resiliency-xid-hotspare-failover-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-gpu-cluster-resiliency-xid-hotspare-failover-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_gpu_cluster_resiliency_xid_hotspare_failover_sizer/README.md)

![Enterprise GPU Cluster Resiliency & Fast Failover Summary](../../assets/svg/enterprise-gpu-cluster-resiliency-xid-hotspare-failover-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Read)

| Dimension | Option A: Passive Ops & Manual Reboot (`30s` NCCL Timeout + Manual Cordon/Reboot + `420s` Cold Image Pull) | Option B: Naive `1+1` Active-Passive Full Duplication (`256` Active + `256` Idle Standby H200s) | Option C (Recommended): **`200ms` DCGM Fault Ejection + Gateway `Token-Offset` Stream Resume + `N+1` Warm Standby Pool (`16× H200 = 6.25%` Overhead · `3.2s` Promotion)** |
| :--- | :--- | :--- | :--- |
| **Target Scenario** | Non-critical lab clusters tolerating 40-minute partial outages | Legacy active-passive DR designs with 50% hardware waste | **Production enterprise AI factory (`256× H200` = `32`× 8-GPU nodes experiencing `2.8` GPU XID / HBM ECC / 400G optical faults per week)** |
| **Mean Time to Recovery (`MTTR`)** | **`42.0 minutes (2,520 s)`** (`30s` NCCL black-hole + manual triage + reboot + cold weight pull) | `5.0 seconds` (traffic shifts to idle cluster, wasting 256 H200s) | **`3.2 seconds` (`787.5×` faster! `200ms` DCGM circuit-break + `0.75s` Host DDR5 weight wake-up + route registration)** |
| **Mid-Stream Request Survival Rate** | **`0.0%`** (in-flight SSE streams abort with `HTTP 502`) | `15.0%` (existing TCP streams still drop on faulted node) | **`99.4%` (gateway transparently replays `prompt + generated_tokens[1..k]` to a healthy replica with `88%` prefix hit, resuming token `k+1` in `380ms`)** |
| **Annual Cluster SLA Availability** | **`99.12%` (`77.1 hours/year` in degraded/black-holed state)** | `99.990%` | **`99.992%` ("Four-Nines+" availability; `<0.70 hours/year` degraded)** |
| **Redundancy GPUs & 3-Year Cost** | `0` spare GPUs (frequent SLA breaches) | **`+256× H200` (`+100%` overhead)** · **`+$20.16M` 3-Yr Cost** | **`+16× H200` (`+6.25%` overhead, running preemptible batch jobs `#771` when healthy) · `$1.26M` 3-Yr Cost (`$18.90M / -93.8%` saved vs. `1+1`)** |

> **Architect's Takeaway**: In a `256× H200` cluster (`32` nodes, `256`× 400G optical transceivers, `2,048` HBM3e stacks), hardware faults occur an average of **`2.8 times/week`**. Because a single GPU hitting **`XID 79` (Fallen Off Bus)** or **`XID 48` (Double-Bit ECC)** hangs `ncclAllReduce` across all 8–16 GPUs in its `TP/EP` group, relying on a `30s` NCCL timeout and `42.0-minute` manual recovery degrades annual availability to **`99.12%` (`77.1h/yr` outage)**, while naive `1+1` cluster duplication wastes **`$20.16M`**. By deploying **(1) `200ms` DCGM + Peer-Relative `ITL` Outlier Ejection** (tripping the Envoy circuit breaker before NCCL hangs black-hole new traffic), **(2) Gateway `Token-Offset` SSE Stream Resume** (replaying `prompt + generated_prefix` to a sibling replica so `99.4%` of interrupted streams resume seamlessly in `380ms`), and **(3) an `N+1` Warm Standby Pool (`16× H200` = `6.25%` overhead)** with weights pinned in Host DDR5 for **`3.2s` promotion (`787.5×` faster `MTTR`)**, enterprises achieve **`99.992%` SLA availability** while saving **`$18.90M (-93.8%)` over 3 years**.

---

## 2. Quantitative Resiliency & Markov Availability Sizing (`256× H200`)

1. **Why Passive Recovery Yields Only `99.12%` Availability (`77.1h/yr` Degraded)**:
   At `2.8` node-level faults/week (`145.6` faults/year across 32 nodes, $\text{MTBF}_{\text{node}} = 1,920\text{ h}$) and $\text{MTTR}_{\text{passive}} = 42.0\text{ min}$, the cluster spends **`77.1 hours/year`** in a degraded or black-holed state.
2. **Why `N+2` Warm Standby Nodes (`16× H200`) Achieve `99.992%` Availability**:
   With `2` warm standby nodes (`16× H200` running preemptible batch jobs with serving weights pinned in Host DDR5) promoting in **`3.2 seconds`**, the probability of $\ge 3$ nodes failing simultaneously within a 4-hour hardware repair window is $P(X \ge 3) < 0.00004$, lifting effective cluster SLA availability to **`99.992%`** at just **`6.25%` hardware overhead (`$1.26M` vs. `$20.16M`)**.

---

## 3. Pre-Production Checklist

- [ ] Wire `DCGM Exporter` (`XID 31, 43, 48, 63, 64, 74, 79, 119, 120`) + `Peer-Relative ITL Outlier Detection` (`ITL > 2.5× median` for 5s) directly to the Envoy AI Gateway outlier circuit breaker (`200ms` ejection).
- [ ] Set `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=5` on online inference pods to eliminate 30-second zombie hangs.
- [ ] Enable stateful `Token-Offset` SSE replay in the AI Gateway so mid-generation node failures resume at token $k+1$ without closing the client HTTP stream.
