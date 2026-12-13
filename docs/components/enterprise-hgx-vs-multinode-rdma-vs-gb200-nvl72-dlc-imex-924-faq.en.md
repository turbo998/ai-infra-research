# Enterprise 8-GPU `HGX (H200/B200)` vs. Multi-Node `RDMA` vs. Rack-Scale `GB200 / GB300 NVL72` Supernode Selection, `>45kW` DLC Threshold & Dual-36-GPU `IMEX` Fault-Domain Sizer (`#924`)

> 🌐 **Language**: **[简体中文 (`enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-imex-924-faq.md`)](enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-imex-924-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#539`)**: **[Open 8-GPU HGX vs. Multi-Node RDMA vs. GB200 NVL72, >45kW DLC & IMEX Sizer H5 Lab](../h5/hgx-vs-multinode-rdma-vs-gb200-nvl72-924-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-imex-924-sizer.html](../reports/enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-imex-924-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-imex-924-cards.html](../reports/enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-imex-924-cards.html)**
> 🔗 **Related Deep Dives**: [NVLink vs. IB/RoCEv2 Fabric (`#913`)](enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-faq.en.md) · [TP/PP/DP/EP Parallelism (`#912`)](enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-faq.en.md)

![Enterprise HGX vs Multi-Node RDMA vs GB200 NVL72 Supernode Summary](../../assets/svg/enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-imex-924-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Half a `GB200 NVL72` Rack (`36× GB200`) Replaces `128× H200` on `671B / 1T+ MoE` (`-$5.60M / -60.7%`)**:
   - Connecting `72` GPUs over a passive copper `NVLink 5` backplane (`1.8 TB/s` per GPU = `36×` faster than `50 GB/s` 400G RDMA) slashes MoE `All-to-All` latency **`14.12×` (`480.0 μs → 34.0 μs`)**. Combined with hardware-native `NVFP4`, per-GPU throughput jumps **`4.57×` (`1,850 → 8,450 tok/s/GPU`)**, compressing a `1,200 QPS` fleet from `128× H200` (`$9.22M`) to **`36× GB200` (`$3.62M`, saving `$5.60M`)**.
2. **The `> 45 kW/Rack` Direct-to-Chip Liquid Cooling (`DLC`) Threshold & Dual-36-GPU `IMEX` Fault Isolation**:
   - Racks exceeding **`45 kW`** (`132 kW` on `NVL72`) require cold-plate `DLC`, lowering facility `PUE` from `1.48` to **`1.11`**.
   - Partitioning each `NVL72` rack into **two independent `36-GPU IMEX` cliques (`6,768 GB` HBM3e each)** prevents a single GPU `Xid` fault from taking down all 72 GPUs.

| Dimension (`1,200 QPS @ 671B/1T MoE`) | 🏢 Single-Node `8× HGX` (`<20kW` Air) | 🌐 Multi-Node `16×8 H200` (`400G RDMA`) | ✅ **Rack-Scale `GB200 NVL72` (`2×36 IMEX` + `132kW DLC`)** | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Scale-Up Domain & Per-GPU Bandwidth** | `8` GPUs · `900 GB/s` | Drops to `50 GB/s` across nodes | **`36 / 72` GPUs · `1,800 GB/s` copper NVLink 5** | **`36×` cross-node bandwidth** |
| **MoE `All-to-All` & Per-GPU Throughput** | Insufficient VRAM for large EP | `480.0 μs` / `1,850 tok/s/GPU` | **`34.0 μs` (`14.12×`) / `8,450 tok/s/GPU` (`4.57×`)** | **Zero optical transceiver bottleneck** |
| **Rack Power, Cooling & Facility `PUE`** | `10.5 kW` Air (`PUE 1.48`) | `35–42 kW` Hybrid (`PUE 1.35`) | **`132 kW` Cold-Plate DLC (`PUE 1.11`, `-25%` power)** | **`>45kW` mandates DLC** |
| **Required Fleet & 3-Year TCO** | — | `128× H200` (`$9.22M`) | **`36× GB200` (`$3.62M`, 50% blast radius)** | **Saves `$5.60M (-60.7%)`** |

---

## ✅ 2. Pre-Production Checklist

- [ ] **Check facility rack power and cooling (`<=35kW` Air/RDHx → `8-GPU HGX`; `>45kW` DLC → `GB200/GB300 NVL72`)**;
- [ ] **Partition every `NVL72` rack into `2× 36-GPU` independent `IMEX` fault domains** via `NMX-C` and `K8s DRA`.
