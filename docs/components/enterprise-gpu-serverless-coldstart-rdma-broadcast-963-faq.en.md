# Enterprise Model Weight Streaming & Sub-4s Serverless GPU Cold-Start (**`OCI Pull` vs. `Dragonfly P2P` vs. `RDMA Peer Broadcast` vs. `CRIU+cuda-checkpoint`**) Sizer (`#963`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-gpu-serverless-coldstart-rdma-broadcast-963-faq.md`)](enterprise-gpu-serverless-coldstart-rdma-broadcast-963-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#578`)**: **[Open 210s→1.4s Cold-Start 3-Phase Calculator, RDMA Peer Weight Broadcast & Warm Buffer Reduction H5 Lab](../h5/gpu-serverless-coldstart-rdma-broadcast-963-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-gpu-serverless-coldstart-rdma-broadcast-963-sizer.html](../reports/enterprise-gpu-serverless-coldstart-rdma-broadcast-963-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-gpu-serverless-coldstart-rdma-broadcast-963-cards.html](../reports/enterprise-gpu-serverless-coldstart-rdma-broadcast-963-cards.html)**
> 🔗 **Related Deep Dives**: [AI Storage 3FS/Lustre/WEKA (`#952`)](enterprise-ai-storage-3fs-lustre-weka-gds-checkpoint-952-faq.en.md) · [AI Network RDMA busbw (`#933`)](enterprise-ai-network-scaleup-scaleout-rocev2-busbw-933-faq.en.md)

![Enterprise Serverless GPU Cold-Start & RDMA Broadcast Summary](../../assets/svg/enterprise-gpu-serverless-coldstart-rdma-broadcast-963-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Traditional `210s` GPU Cold-Starts Force Enterprises to Keep `24× H200 ($1.73M)` in Idle Warm Reserve**:
   - Pulling a `22 GB` container image (`85s`) + reading `70 GB` of `70B FP8` weights over shared TCP storage (`95s`) + JIT-compiling `CUDA Graphs` (`30s`) takes **`210 seconds`** — forcing operators to over-provision `24× H200` warm idle buffer GPUs to absorb traffic spikes during scale-out.
2. **Sub-4s Scale-Out via `GPUDirect RDMA Peer Weight Broadcast (3.8s)` & `CRIU + cuda-checkpoint (1.4s)` (Saving `-$1.44M / -83.3%`)**:
   - Decoupling weights from pre-warmed runtime images (`0.8s` start), broadcasting the `70 GB` weights **directly from an already-running peer Pod's `H200 HBM` over `46.8 GB/s` `GPUDirect RDMA` (`1.5s`)**, and loading pre-cached `CUDA Graph` binaries (`1.5s`) cuts scale-out cold-start **`55.3×` (`210s → 3.8s`, or `1.4s` via local `CRIU + cuda-checkpoint` snapshot restore)** — shrinking the warm idle buffer from `24× H200 ($1.73M)` to **`4× H200 ($0.29M, saving -$1.44M / -83.3%)`**.

| Cold-Start Phase (`70B FP8 = 70 GB` Weights) | ⛔ Legacy Registry Pull + Shared NAS TCP | ⚠️ `Dragonfly P2P` + Local NVMe `mmap` | ✅ Pre-Warmed Base + `RDMA Peer HBM Broadcast` (`3.8s`) / `CRIU` (`1.4s`) |
| :--- | :--- | :--- | :--- |
| **1. Container Startup** | `85.0 s` | `4.5 s` (`Nydus` lazy pull) | **`0.8 s` (Decoupled pre-warmed runtime image)** |
| **2. `70 GB` Weight Transfer to HBM** | `95.0 s` (Storage congestion) | `14.0 s` (Local NVMe) | **`1.5 s` (`70 GB / 46.8 GB/s` Peer GPU-to-GPU RDMA)** |
| **3. `CUDA Context` & Graph Compile** | `30.0 s` (Fresh JIT) | `9.5 s` | **`1.5 s` (Cached `TORCHINDUCTOR_CACHE_DIR`) / `0.2 s` (`CRIU`)** |
| **Total Cold-Start & Required Warm Reserve** | **`210.0 s` → `24× H200 ($1.73M)`** | `28.0 s` → `12× H200 ($0.86M)` | **`3.8 s / 1.4 s` → `4× H200 ($0.29M, Saves -$1.44M / -83.3%)`** |

---

## ✅ 2. Pre-Production Checklist

- [ ] Never bake `.safetensors` weights into Docker/OCI image layers; persist `TORCHINDUCTOR_CACHE_DIR` across restarts and stream scale-out weights from active peer GPU HBM over **`GPUDirect RDMA`**.
