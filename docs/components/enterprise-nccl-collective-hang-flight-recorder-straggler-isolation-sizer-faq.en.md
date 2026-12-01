# Enterprise AI Cluster Collective Hang Diagnosis (`PyTorch NCCL Flight Recorder`), Grey-Failure Straggler Detection (`PCIe x16→x4 Downgrade / Thermal Throttling / Optical BER`) & `75s` Auto-Recovery SRE Sizer (`#698`)

> **Language / 语言**: [简体中文](./enterprise-nccl-collective-hang-flight-recorder-straggler-isolation-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/nccl-collective-hang-flight-recorder-straggler-isolation-sizer-lab.html) · [🧮 Interactive Capacity Sizer](../reports/enterprise-nccl-collective-hang-flight-recorder-straggler-isolation-sizer.html) · [🃏 7-Card 4:5 Visual Report](../reports/enterprise-nccl-collective-hang-flight-recorder-straggler-isolation-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_nccl_collective_hang_flight_recorder_straggler_isolation_sizer/run.py)

---

## 📌 3-Minute Executive Summary for Cloud & AI Solution Architects

In a `512× H200` (`64-node`) synchronous training or `Wide-EP MoE` cluster, the most expensive outages are not hard node power-offs—they are **Grey-Failure Stragglers** (`1` degraded GPU running at `45%` speed forcing all `511` healthy GPUs to wait at every collective barrier) and **NCCL Collective Hangs** (where the default `1,800s` `NCCL_TIMEOUT` burns `512` GPUs at `100%` spin-wait for `30 minutes` before dumping `512` identical timeout stack traces, requiring `3.5–4.0 hours` of manual SSH binary-search bisecting!).

For a **`512× H200` cluster (`96` grey-failure/hang events/year)**, this playbook establishes the deterministic `75-second` recovery architecture (`Scheme C`):

1. **`12-Second` Deterministic Root-Rank Pinpointing via `PyTorch / NCCL Flight Recorder`**:
   - Enabling `TORCH_NCCL_TRACE_BUFFER_SIZE=2048` and `TORCH_NCCL_DUMP_ON_TIMEOUT=1` records the last `2,048` collective sequence IDs (`op_id`) in shared memory. When a **`45s` watchdog** triggers, comparing `last_started_op_id` across ranks pinpoints the exact straggler/hung node in **`12.0 seconds` (`100%` accuracy, zero manual bisect runs)**.
2. **Pre-Hang Interception of the 4 Canonical Hardware Grey Failures (`G1–G4`)**:
   - **`G1` PCIe Gen5 Link Downgrade (`x16 → x4`)** (`-48.5%` cluster MFU), **`G2` Optical Pre-FEC BER `>10^-5`** (`-39.2%` MFU), **`G3` DLC Cold-Plate Thermal Throttling** (`-41.8%` MFU, caught in `15s` via $T_i / \text{Median}(T) > 1.08$), and **`G4` HBM3e Row-Remap / ECC Storm** (`-32.0%` MFU).
3. **Quantitative Impact (`192.0×` Faster `MTTR`, `+22.2 pts` Goodput, `$7.42M` Saved Over 3 Years)**:
   - Slashes `MTTR` from `240.0 min` to **`1.25 min` (`75s` = `45s` watchdog + `12s` RCA + `18s` warm spare swap)**, lifts cluster Goodput from `76.4%` to **`98.6%` (recovering `113.7` H200 GPUs)**, and saves **`$7,418,240` over 3 years**.

![Enterprise AI Cluster Collective Hang & Straggler Sizer Summary](../../assets/svg/enterprise-nccl-collective-hang-flight-recorder-straggler-isolation-sizer-faq-summary.svg)

---

## 📊 Three-Scheme `MTTR`, Cluster Goodput & 3-Year Recovered Compute Matrix (`512× H200`)

| Dimension | Scheme A: Default `1,800s` Timeout + Manual Bisect | Scheme B: `120s` Timeout + Blind In-Place Restart | Scheme C (`#698` Recommended): `45s` Watchdog + `12s` Flight Recorder + Warm Swap |
| :--- | :---: | :---: | :---: |
| **Root-Rank RCA Time** | `12,600.0 s` (`3.5 hrs`) ❌ | `1,800.0 s` *(re-hits bad node)* | **`12.0 s` ✅ (`op_id` lag comparison)** |
| **End-to-End `MTTR`** | `240.0 min` (`4.0 hrs`) ❌ | `42.0 min` ⚠️ | **`1.25 min` (`75 s`, `192.0×` faster) ✅** |
| **Effective Cluster `Goodput`** | `76.4%` ❌ | `85.2%` | **`98.6%` (`+22.2 pts`) ✅** |
| **Equivalent Wasted `H200` GPUs** | `120.8 H200s` | `75.8 H200s` | **`7.1 H200s` (Recovers `113.7 H200s`!)** |
| **3-Year Wasted Compute Cost** | `$7,881,475` | `$4,945,495` | **`$463,235` (Saves `$7,418,240` over 3 years)** |
