# Enterprise Multi-Model GPU Consolidation (`NVIDIA Dynamo / vLLM V1` `0.65s` Pinned-DDR5 Sleep/Wake Switching vs. Hardware `MIG` vs. `CUDA MPS` vs. Dedicated Silos), Interference Matrix & Fleet Capacity Sizer (`#694`)

> **Language / 语言**: [简体中文](./enterprise-multimodel-gpu-consolidation-sleep-wake-mig-mps-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/multimodel-gpu-consolidation-sleep-wake-mig-mps-sizer-lab.html) · [🧮 Interactive Capacity Sizer](../reports/enterprise-multimodel-gpu-consolidation-sleep-wake-mig-mps-sizer.html) · [🃏 7-Card 4:5 Visual Report](../reports/enterprise-multimodel-gpu-consolidation-sleep-wake-mig-mps-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_multimodel_gpu_consolidation_sleep_wake_mig_mps_sizer/run.py)

---

## 📌 3-Minute Executive Summary for Cloud & AI Solution Architects

In mature enterprise AI platforms, the largest TCO leak is rarely a single slow model—it is **Multi-Model GPU Sprawl (`18+` specialized models across business units)** where each department demands dedicated 24/7 GPUs. Provisioning dedicated `TP=2/4` pods for **`18` production models** (`8` small `≤14B` specialist/guardrail/reranker models + `4` continuous `70B` core models + `6` bursty departmental full-fine-tuned `70B` models at `22%` duty cycle, `240 QPS` aggregate) requires **`64× H200` (`$1.39M/yr`)** at just **`18.4%` average GPU utilization**.

This playbook establishes the exact architectural boundaries and math for **`Hardware MIG` vs. `CUDA MPS` vs. `vLLM V1 / SGLang / Dynamo Level-1 0.65s Sleep-Wake`**:

1. **Why Kubernetes `Scale-to-Zero` Fails on `70B` LLMs (`145s` vs. `0.65s` = `223.1×` Faster Wakeup)**:
   - **K8s Cold Start (`145,000 ms`)**: Restarting a terminated `70B` pod, initializing NCCL, loading `72 GB` weights over network storage, and capturing CUDA Graphs takes **`145 seconds`**, causing 100% client request timeouts.
   - **`vLLM V1 / Dynamo Level-1 Sleep-Wake` (`650 ms`)**:
     - **Sleep**: Unmaps HBM physical pages (`cuMemUnmap`) after backing up the `36.0 GB/GPU` (`TP=2`) FP8 weight shard in **Host Pinned DDR5 (`2,304 GB/node`)**, shrinking HBM footprint from `36.0 GB` to **`0.58 GB` (`98.4%` weight HBM freed)** while keeping the process and compiled CUDA Graphs resident in host RAM.
     - **Wakeup**: Streams `36.0 GB/GPU` over dedicated PCIe Gen5 x16 (`56.0 GB/s` effective DMA) in $36.0 / 56.0 = \mathbf{643\text{ ms}} + 7\text{ ms rebind} = \mathbf{650\text{ ms}}$ (`223.1×` faster than K8s cold start), delivering a **`920 ms` cold-hit `P99 TTFT`**.
2. **Three-Tier Consolidation Architecture (`Scheme C`: `64 → 24× H200`, `-62.5%` GPUs, Saving `$2.61M` Over 3 Years)**:
   - **`4× H200 Hardware MIG Pool`** (`1g.18gb / 2g.35gb` slices) for `8` small `≤14B` models with **`0.0%` cross-tenant jitter**;
   - **`12× H200 Hot PD Pool`** for `4` high-traffic core `70B` models (`245 ms` `P99 TTFT`, `13.6 ms` `P99 TPOT`);
   - **`8× H200 Pinned-DDR5 Sleep-Wake Pool`** time-multiplexing `6` low-duty departmental `70B` models (`920 ms` wake-hit `TTFT`), lifting cluster utilization from `18.4%` to **`78.6%` (`4.27×`)** and saving **`$2,609,760` over 3 years** (`99.5%` SLA Goodput).

![Enterprise Multi-Model GPU Consolidation Summary](../../assets/svg/enterprise-multimodel-gpu-consolidation-sleep-wake-mig-mps-sizer-faq-summary.svg)

---

## 📊 Three-Scheme Capacity, Utilization, Wakeup Latency & 3-Year TCO Matrix (`18` Models, `240 QPS`)

| Dimension | Scheme A: Dedicated 24/7 GPU Silos<br>(`64× H200`, Zero Sharing) | Scheme B: Naive K8s `Scale-to-Zero` (`145s`) + `MPS`<br>(`36× H200`) | Scheme C (`#694` Recommended): `4 MIG + 12 Hot + 8 Sleep-Wake`<br>(`24× H200` 3-Tier Pool) |
| :--- | :---: | :---: | :---: |
| **Total Fleet (`H200 141GB`)** | `64× H200` | `36× H200` | **`24× H200` (`-62.5%` vs. Scheme A)** |
| **Average Cluster GPU Utilization** | `18.4%` | `54.2%` | **`78.6%` (`4.27×` higher utilization)** |
| **Hot Model `P99 TTFT`** | `235.0 ms` ✅ | `680.0 ms` ❌ *(MPS contention)* | **`245.0 ms` ✅** |
| **Bursty Model Wakeup `P99 TTFT`** | `235.0 ms` *(idle waste)* | **`145,000.0 ms` (`145s` timeout!)** ❌ | **`920.0 ms` ✅ (`650ms` DMA wake + `270ms` prefill)** |
| **Decode `P99 TPOT`** | `13.2 ms` ✅ | `46.8 ms` ❌ | **`13.6 ms` ✅** |
| **Joint `SLA Goodput`** | `99.6%` | `68.2%` ❌ | **`99.5%` (`+31.3 pts` vs. Scheme B)** |
| **3-Year Total TCO** | `$4,175,616` | `$2,348,784` | **`$1,565,856` (Saves `$2,609,760` over 3 years)** |
