# Enterprise GPU Cluster Orchestration (`Kubernetes Kueue TAS + DRA` vs. `Slurm / Slinky`) & GPU Sharing (`NVIDIA MIG` vs. `MPS` vs. `HAMi`) Tidal Reuse Guide (`#951`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-faq.md`)](enterprise-k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#566`)**: **[Open K8s Kueue Tidal Borrowing, MIG/MPS/HAMi Isolation Matrix & Fleet Sizer H5 Lab](../h5/k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-sizer.html](../reports/enterprise-k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-cards.html](../reports/enterprise-k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-cards.html)**
> 🔗 **Related Deep Dives**: [Cluster Orchestration (`#859`)](enterprise-gpu-cluster-orchestration-slurm-vs-k8s-kueue-volcano-mig-hami-sizer-faq.en.md)

![Enterprise GPU Orchestration & MIG/MPS/HAMi Sharing Sizer Summary](../../assets/svg/enterprise-k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Hardware `NVIDIA MIG` (`1g.18gb / 2g.35gb`) for Production Small Models (`28 GPUs ➔ 4× H200`, `0.0%` Blast Radius)**:
   - Unlike `CUDA MPS` or `Time-Slicing` (where a single tenant's `Xid 31` / OOM fault crashes all 7 co-located processes on the GPU), hardware **`MIG`** partitions `4× H200` into **`28 × 1g.18gb` hardware-isolated instances** with dedicated HBM memory controllers, L2 cache, and SMs — saving **`24× H200 ($1.73M)`** with **`0.0%` cross-tenant fault propagation**.
2. **Unified `Kubernetes + Kueue TAS + DRA` Tidal Pool (`144× H200 ($10.37M) ➔ 68× H200 ($4.90M)`, Saving `-$5.47M / -52.8%`)**:
   - Replacing separate K8s serving (`64` GPUs) and Slurm training (`52` GPUs) silos with a unified **`K8s + Kueue Cohort`** allows nighttime (`22:00–07:00`) preemptible training jobs to borrow `48` idle online inference GPUs — lifting 24-hour utilization from `38.5%` to **`86.4%`** and saving **`76× H200 ($5.47M)`**.

| Metric (`28` Small Models + `64`-GPU Serving + Training) | ⛔ Separate K8s + Slurm Silos (`144× H200`) | ⚠️ Software `CUDA MPS` Sharing (`84× H200`) | ✅ Unified `K8s + Kueue TAS` + `4×H200 MIG` (`68× H200`) | Architect Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **GPUs for `28` Small Models (`1B–7B`)** | `28× H200` (`11%` VRAM util) | `4× H200` (Shared fault domain) | **`4× H200` (`28 × 1g.18gb` Hardware MIG)** | **`-85.7%` small-model GPUs** |
| **Cross-Tenant Crash Blast Radius** | `0.0%` | **`100.0%` (1 Xid kills all 7 tenants)** | **`0.0%` (Hardware memory/SM isolation)** | **Zero noisy-neighbor crashes** |
| **24-Hour Fleet Utilization** | `38.5%` | `72.0%` | **`86.4%` (`Kueue Cohort` nighttime borrowing)** | **`2.24×` higher utilization** |
| **3-Year Fleet & Total TCO** | `144× H200` (`$10.37M`) | `84× H200` (`$6.05M`) | **`68× H200` (`$4.90M`)** | **Saves `$5.47M (-52.8%)`** |

---

## ✅ 2. Pre-Production Checklist

- [ ] Consolidate all `< 18 GB` production models (Embedding, Reranker, OCR, VAD) onto **`1g.18gb` Hardware `MIG`** slices;
- [ ] Standardize on **`Kubernetes + Kueue TAS + DRA`** to share idle nighttime inference GPUs with preemptible post-training workloads.
