# Enterprise GPU Cluster Orchestration & Virtualization Selection: Slurm vs. K8s (Kueue / Volcano / KAI) + MIG / MPS / HAMi Tidal Sizer

> **Target Audience**: **Cloud & AI Solution Architects** designing multi-tenant enterprise GPU clusters. This guide compares **cluster schedulers (`Slurm` vs. `Kubernetes + Kueue TAS / Volcano / NVIDIA KAI`) and GPU sharing mechanisms (`Hardware MIG` vs. `CUDA MPS` vs. software `HAMi / vCUDA`)**, proving why siloed Inference (`64× H200`), Training (`64× H200`), and Auxiliary 1-Model-per-GPU (`16× H200`) clusters suffer `38.5%` average utilization (`144× H200 = $10.37M`), and how a **Unified K8s `Kueue TAS + DRA` Day/Night Tidal Pool (`64× H200`) + `4× H200` Hardware `MIG 1g.18gb` Pool (`28` isolated slices)** lifts utilization to **`84.6%`** while shrinking the fleet to **`68× H200` (`$4.90M`, saving `$5.47M / -52.8%`)**.
> - **中文伴侣版本 (Chinese Companion)**: [企业级智算集群调度与 GPU 虚拟化选型指南](./enterprise-gpu-cluster-orchestration-slurm-vs-k8s-kueue-volcano-mig-hami-sizer-faq.md)
> - **Interactive H5 Learning Lab (`#474`)**: [gpu-cluster-orchestration-slurm-k8s-kueue-mig-hami-lab.html](../h5/gpu-cluster-orchestration-slurm-k8s-kueue-mig-hami-lab.html)
> - **Standalone HTML Sizer**: [enterprise-gpu-cluster-orchestration-slurm-vs-k8s-kueue-volcano-mig-hami-sizer.html](../reports/enterprise-gpu-cluster-orchestration-slurm-vs-k8s-kueue-volcano-mig-hami-sizer.html)
> - **7-Card 4:5 Visual Deck**: [enterprise-gpu-cluster-orchestration-slurm-vs-k8s-kueue-volcano-mig-hami-sizer-cards.html](../reports/enterprise-gpu-cluster-orchestration-slurm-vs-k8s-kueue-volcano-mig-hami-sizer-cards.html)

![Enterprise GPU Cluster Orchestration Architecture Summary](../../assets/svg/enterprise-gpu-cluster-orchestration-slurm-vs-k8s-kueue-volcano-mig-hami-sizer-faq-summary.svg)

---

## 1. Executive Summary (`64-GPU` Daytime Inference + `64-GPU` Nighttime Finetuning + `28` Aux Models)

| Metric | ⛔ Anti-Pattern: Siloed Clusters + Default K8s + Software `vCUDA` | 🧱 Option A: Dedicated `Slurm` Training + Static K8s Inference | ✅ Option B (Recommended): `K8s + Kueue TAS / KAI + DRA + Hardware MIG + Tidal Sharing` | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Total Fleet Size (`H200`)** | `64 (Inf) + 64 (Train) + 16 (Aux) = 144× H200` | `128× H200` (No cross-stack borrowing) | **`64 (Tidal Pool) + 4 (Hardware MIG 28-slice) = 68× H200`** | **`-76× H200` (`-52.8%` GPUs)** |
| **24-Hour Average GPU Utilization** | `38.5%` (Inference idle at night; Aux `<12%` SM util) | `44.0%` | **`84.6%`** (Daytime online SLA + nighttime automatic batch lending) | **`+46.1 pts` utilization** |
| **Cross-Tenant Fault Blast Radius** | `100.0%` (Software `LD_PRELOAD` shares single CUDA context) | N/A | **`0.0%` (Hardware `MIG 1g.18gb` isolates memory controllers & crossbar)** | **Zero noisy-neighbor crashes** |
| **Multi-Node `TP/EP` Rail Locality** | Scattered across Spine (`+240%` comm latency) | ✅ Native `topology/tree` | **✅ `Kueue TAS + K8s DRA` `100%` NVSwitch & Leaf-local** | **Zero-hop RDMA locality** |
| **3-Year GPU TCO** | **`$10.37M`** | `$9.22M` | **`$4.90M`** | **Saves `$5.47M` (`-52.8%`)** |

---

## 2. Production Landing Checklist

- [ ] **Cluster Scheduler**: Consolidate separate inference and training silos onto **`Kubernetes + Kueue (TAS) / Volcano / NVIDIA KAI`** with Day/Night **`Cohort` Tidal Preemption**;
- [ ] **Topology & NIC Alignment**: Enable **`Kueue TAS` + `K8s DRA`** to lock `TP=8` inside a single `NVSwitch` node and co-allocate `GPUDirect RDMA` NICs (`mlx5_0..7`) with GPU NUMA;
- [ ] **GPU Partitioning Tier**: Enforce **Hardware `MIG` (`1g.18gb`)** for multi-tenant production auxiliary models (`0.0%` fault blast radius) and restrict software `HAMi / vCUDA` to Dev/Test notebooks.
