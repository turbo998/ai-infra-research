# Enterprise GPU Cluster Orchestration & Fractional Sharing Sizer Guide: `Bare-Metal Slurm` vs. `Kubernetes + Kueue TAS + DRA` × `Hardware MIG` vs. `CUDA MPS` vs. `Time-Slicing` (#793)

> **Language / 语言**: [简体中文](./enterprise-k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_k8s_kueue_tas_slurm_mig_mps_gpu_sharing_scheduler_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise GPU Orchestration Slurm vs K8s Kueue TAS & Hardware MIG/MPS/Time-Slicing Sizer Summary](../../assets/svg/enterprise-k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | Option A: Siloed Pools (`Slurm 96-GPU Training` + `K8s 192-GPU Serving` · Whole-GPU Small Models) | Option B: Default `kube-scheduler` + `Time-Slicing` GPU Sharing | Option C: K8s Basic `PodGroup` + `CUDA MPS` Sharing (Topology-Blind) | Option D: **K8s + `Kueue TAS` (Topology-Aware Gang + Diurnal Tidal Preemption) + `DRA Hardware MIG`** ✅ |
|---|---|---|---|---|
| **Target Shared Enterprise Workload** | Daytime: `160× H200` LLM PD Serving + `30` small microservices (`Embedding/Reranker/OCR/Guardrail`); Nighttime: `96× H200` GRPO/SFT post-training | Same (co-located without hardware memory isolation or leaf-switch placement) | Same (`CUDA MPS` spatial sharing, where any tenant CUDA segfault kills all co-tenants on the GPU) | Same (daytime LLM SLA priority, `21:00–07:00` tidal reclamation of idle inference GPUs for training, hardware MIG for small models) |
| **GPUs Used by `30` Small Microservices** | **`32× H200`** (`1` whole `141GB H200` per `4GB` model = **`11.4%` HBM utilization**) | **`8× H200`** (`Time-Slicing` context switches inflate `P99` to **`68.0ms`** & cause cross-tenant OOMs) | **`6× H200`** (`P99 = 9.5ms`, but **`100%` fault blast radius** on any process crash) | **`6× H200` (`7× 1g.18gb` / `3× 2g.35gb` Hardware MIG via K8s `DRA` · Saves `26× H200 / -81.2%`)** |
| **Small-Model `P99` Latency & Blast Radius** | `8.2 ms` / `0%` (wasteful whole-GPU isolation) | `68.0 ms` ❌ (`8.1×` context-switch spike) / **`100%` OOM blast radius** ❌ | `9.5 ms` / **`100%` fatal fault propagation across shared CUDA context** ❌ | **`8.4 ms` ✅ / `0%` blast radius (dedicated SMs, HBM controllers, Crossbar & L2 Cache)** ✅ |
| **96-GPU Multi-Node Training Effective MFU** | `91.2%` (Slurm `topology/tree` leaf-switch placement) | **`56.0%`** ❌ (random spine-crossing placement causes RoCE congestion) | **`62.5%`** ❌ (gang-scheduled but topology-blind across racks) | **`91.5%` ✅ (`Kueue TAS` enforces rack & leaf-switch locality, matching bare-metal Slurm)** |
| **24-Hour Cluster Effective GPU Utilization** | **`44.2%`** (serving pool sits `65%` idle at night; training pool queues by day) | `58.0%` | `64.5%` | **`88.6%` ✅ (reclaims `96–112× H200` idle nighttime inference GPUs via graceful `3.1s` checkpoint preemption)** |
| **Total Fleet & 3-Year TCO** | **`288× H200` (`$22.68M`)** | **`240× H200` (`$18.90M`)** | **`224× H200` (`$17.64M`)** | **`168× H200` (`$13.23M` · Saves `120× H200` = `$9.45M / -41.7%` over 3 years)** |

---

## 2. Core Architectural Deep Dive: Hardware `MIG` vs. `MPS` vs. `Time-Slicing` & `Kueue TAS` Tidal Scheduling

### Q1: Why must production multi-tenant microservices (`Embedding / Reranker / OCR / Guardrail`) use Hardware `MIG` instead of `Time-Slicing` or `CUDA MPS`?
1. **`Time-Slicing` (`68.0ms` P99 · `100%` OOM Blast Radius)**: Context-switches the entire GPU every few milliseconds, flushing caches (`8.1×` tail latency inflation) with zero HBM capacity isolation.
2. **`CUDA MPS` (`9.5ms` P99 · `100%` Crash Blast Radius)**: Eliminates context switches by multiplexing kernels onto idle SMs, but all processes share one virtual address space and memory controller — an out-of-bounds pointer or Xid in one container immediately terminates every container sharing that GPU.
3. **Hardware `MIG` (`8.4ms` P99 · `0%` Blast Radius)**: Physically partitions SMs, HBM capacity, memory controllers, and L2 cache in silicon (`7× 1g.18gb` or `3× 2g.35gb` on `H200`). Packing `30` auxiliary models onto **`6× H200`** via K8s Dynamic Resource Allocation (`DRA`) saves **`26× H200` (`-81.2%` = `$2.05M`)** with zero noisy-neighbor interference.

### Q2: How does `Kubernetes + Kueue TAS` match `Slurm` `91.5%` MFU while eliminating a separate `96-GPU` training cluster (`-$7.56M`)?
- **`Kueue Topology-Aware Scheduling (TAS)`** places all ranks of a gang-scheduled training or MoE job inside the minimum number of Leaf switches (`topology.kueue.x-k8s.io/leaf-switch`), preventing the `-38.6%` MFU drop (`56.0%` vs. `91.5%`) seen with default `kube-scheduler`.
- **Diurnal Tidal Preemption (`21:00–07:00`)**: When daytime inference traffic drops `70%` at night, HPA/KEDA scales down Decode/Prefill replicas, and `Kueue` lends **`96–112× H200`** to overnight `GRPO / SFT` post-training. At `07:45`, `Kueue` sends `SIGTERM` to trigger a **`3.1s` Pinned-DRAM async checkpoint** before returning the GPUs to daytime serving — lifting 24-hour utilization from **`44.2%` to `88.6%`** and cutting total fleet size from `288× H200` to **`168× H200` (`-$9.45M`)**.

---

## 3. Quantitative Decision Matrix (`160` Daytime Serving GPUs + `30` Small Models + `96` Nighttime Training GPUs)

| Metric | Option A: Siloed Slurm + K8s | Option B: K8s + `Time-Slicing` | Option C: K8s + `CUDA MPS` | Option D: **K8s `Kueue TAS` + `DRA MIG`** ✅ |
|---|---|---|---|---|
| **GPUs for `30` Small Microservices** | `32× H200` (`11.4%` HBM util) | `8× H200` | `6× H200` | **`6× H200` (`82.4%` util · `-81.2%` GPUs)** |
| **Small-Model `P99` Latency & Blast Radius** | `8.2 ms` / `0%` | `68.0 ms` ❌ / `100%` OOM ❌ | `9.5 ms` / `100%` Fault ❌ | **`8.4 ms` ✅ / `0%` Silicon Isolation ✅** |
| **96-GPU Multi-Node Training MFU** | `91.2%` | `56.0%` ❌ | `62.5%` ❌ | **`91.5%` ✅** |
| **24-Hour Cluster Effective Utilization** | `44.2%` | `58.0%` | `64.5%` | **`88.6%` ✅** |
| **Total Fleet & 3-Year TCO** | `288× H200` (`$22.68M`) | `240× H200` (`$18.90M`) | `224× H200` (`$17.64M`) | **`168× H200` (`$13.23M` · Saves `$9.45M`)** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Mandate Hardware `MIG` (`1g.18gb` / `2g.35gb`) via K8s `DRA` for All Small Models (`<32GB`)**: Never use `Time-Slicing` in production or share `CUDA MPS` across untrusted microservices.
- [ ] **2. Enforce `Kueue TAS` Leaf-Switch Locality on All Multi-Node Jobs**: Label every node with its TOR/Leaf switch ID and require rack-aligned gang scheduling.
- [ ] **3. Wire `Kueue` Preemption `SIGTERM` to `3.1s` Two-Phase Host-DRAM Checkpointing**: Guarantee zero lost training steps during the `07:45` morning inference scale-up.
