# Enterprise Kubernetes GPU Autoscaling & Sub-6s Cold-Start Selection Guide: `Legacy HPA (GPU_UTIL) + 420s Image Pull` vs. `KEDA Queue/KV Metrics + 5.5s RDMA P2P Weight Broadcast + 0.75s DDR5 Sleep-Wake` Sizer (`#764`)

> **Language / 语言**: [简体中文](./enterprise-k8s-gpu-autoscaling-keda-rdma-coldstart-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/k8s-gpu-autoscaling-keda-rdma-coldstart-lab.html) · [🧮 Interactive HTML Sizer](../reports/enterprise-k8s-gpu-autoscaling-keda-rdma-coldstart-sizer.html) · [🃏 7-Card 4:5 Visual Report](../reports/enterprise-k8s-gpu-autoscaling-keda-rdma-coldstart-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_k8s_gpu_autoscaling_keda_rdma_coldstart_sizer/run.py)

![Enterprise K8s GPU Autoscaling KEDA & Sub-6s RDMA Cold-Start Sizer Summary](../../assets/svg/enterprise-k8s-gpu-autoscaling-keda-rdma-coldstart-sizer-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Legacy K8s `HPA` on `GPU_UTIL` + `420 s` Monolithic Container Image Pulls Force `37.5%` Static GPU Over-Provisioning**:
   - In memory-bandwidth-bound LLM Decode, `DCGM_FI_DEV_GPU_UTIL` stays pegged at `95%–99%` whether batch size is `B=2` or `B=64`. Meanwhile, pulling a `150 GB` container image + loading `144 GB` weights over NFS + recompiling `CUDA Graphs` takes **`420 seconds (7 minutes)`**, forcing teams to keep all **`64× H200` peak GPUs** running idle 24/7 (`$4.18M` 3-year TCO).
2. **`KEDA` (`kv_cache_usage > 75%` & `waiting_queue > 4`) + `5.5 s` `400G RDMA` P2P Weight Broadcast + `0.75 s` `Host Pinned DDR5` Sleep-Wake**:
   - Decouples the `3.5 GB` engine image from model weights, persists `torch.compile / CUDA Graph` caches, streams `144 GB` weights directly from peer pods' HBM over **`400G GPUDirect RDMA` (`48 GB/s`) in `3.0 s` (`5.5 s` total cold start, `76.4×` faster)**, and wakes co-located tidal training GPUs from `Host Pinned DDR5` in **`0.75 s`**.
   - Trims average online-reserved fleet from `64× H200` to **`40× H200` (`-37.5%`, freeing `24` GPUs for post-training/batch)**, eliminates burst `HTTP 429` drops (`0.0%`), and saves **`$1.57M` over 3 years**.

---

## 📊 2. 4-Way Kubernetes GPU Autoscaling & Cold-Start Matrix (`350 QPS` Peak · `3.4×` Diurnal Ratio)

| Metric | 1. Legacy `HPA (GPU_UTIL)`<br>+ `420s` Monolithic Image | 2. `KEDA` + Object Store<br>(`S5cmd / Nydus` · `48s` Start) | 3. `KEDA` + `3FS / Lustre GDS`<br>(`14.5s` Storage Read) | 4. `#764` `KEDA` + `5.5s RDMA P2P`<br>**+ `0.75s DDR5 Sleep-Wake` (`40× H200`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Pod Scale-Out Readiness (`Cold Start`)** | `420.0 s` ❌ | `48.0 s` ⚠️ | `14.5 s` ✅ | **`5.5 s` (RDMA P2P) / `0.75 s` (DDR5 Wake)** |
| **Burst Spike `HTTP 429` Drop Rate** | `18.4%` *(or Pin 64 GPUs)* | `6.2%` ❌ | `1.1%` | **`0.0%` ✅ (`76×–560×` Faster Scale-Out)** |
| **Effective Online-Reserved `H200`s** | `64× H200` *(Pinned 24/7)* | `52× H200` | `44× H200` | **`40× H200` (`-37.5%` · Frees `24` GPUs)** |
| **24-Hour Cluster Effective Utilization** | `41.2%` ❌ | `58.4%` | `76.5%` | **`91.2%` ✅ (Tidal Training Backfill)** |
| **3-Year Online Serving TCO (`USD`)** | `$4,175,616` | `$3,392,688` | `$2,870,736` | **`$2,609,760` (Saves `$1.57M / -37.5%`)** |

---

## ✅ 3. Pre-Production Architect Checklist

- [ ] **Trigger `KEDA` on `kv_cache_usage_perc > 75%` and `num_requests_waiting > 4`**, never on `DCGM_FI_DEV_GPU_UTIL`.
- [ ] **Keep Engine Images `<5 GB`**, persist `VLLM_CACHE_ROOT` graph caches, and stream weights peer-to-peer over `RDMA` (`5.5 s`) or wake from `Host Pinned DDR5` (`0.75 s`).
