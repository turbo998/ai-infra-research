# Enterprise AI High-Speed Interconnect Guide: Scale-Up (`NVLink 4/5 & NVSwitch`) vs. Scale-Out (`InfiniBand NDR/XDR` vs. `RoCEv2 AI Ethernet`), `GPUDirect RDMA` Zero-Copy, `PFC+ECN+DCQCN` Watermarks & `algbw/busbw` Sizer (`#913`)

> 🌐 **Language**: **[简体中文 (`enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-faq.md`)](enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#528`)**: **[Open NVLink vs. IB/RoCEv2, GPUDirect Zero-Copy, DCQCN Watermarks & busbw Sizer H5 Lab](../h5/nvlink-ib-rocev2-gpudirect-dcqcn-913-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-sizer.html](../reports/enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-cards.html](../reports/enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-cards.html)**
> 🔗 **Related Deep Dives**: [IB vs. RoCEv2 Fundamentals (`ib-vs-ethernet-roce-selection-faq.en.md`)](ib-vs-ethernet-roce-selection-faq.en.md) · [2-Tier Rail-Optimized + PXN BOM Sizer (`#847`)](enterprise-rdma-rail-optimized-vs-fattree-pxn-optical-bom-sizer-faq.en.md) · [H5 Academy Chapter 06](../h5-academy/06-rdma-roce-nvlink.html)

![Enterprise AI High-Speed Network NVLink vs IB/RoCEv2 Summary](../../assets/svg/enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Scale-Up (`NVLink / NVSwitch`) vs. Scale-Out (`InfiniBand / RoCEv2`): The `18×` Bandwidth & `6×` Latency Gap**:
   - **Scale-Up (`900 GB/s` on NVLink 4 / `1,800 GB/s` on NVLink 5 bidirectional, `~1.5 μs` latency)**: Confine latency-sensitive **`TP <= 8` (`160` All-Reduces/token)** strictly inside the Scale-Up domain (`HGX` 8-GPU node or `GB200 NVL72` rack).
   - **Scale-Out (`50 GB/s` on `400G NDR/RoCEv2` / `100 GB/s` on `800G XDR` unidirectional, `2–8 μs` latency)**: Dedicated to **PD Disaggregation KV transfers, MoE `DeepEP All-to-All`, and distributed training `FSDP2 / DP / PP`**.
2. **GPUDirect RDMA Zero-Copy vs. The BIOS `PCIe ACS` Trap (`12.8 GB/s → 46.8 GB/s`, `3.66×` Speedup)**:
   - When BIOS `PCIe ACS (Access Control Services)` is left enabled by default, PCIe P2P transactions between the GPU and its paired RDMA NIC are forced to detour through the CPU Root Complex and host DRAM bounce buffers, collapsing `400G` collective `busbw` by **`-72.6%` (`46.8 → 12.8 GB/s`)**. Disabling `ACS` and loading `nvidia-peermem` restores **`46.8 GB/s` (`93.6%` line rate)**.
3. **Switch Buffer Watermark Law (`ECN K_min << K_max << PFC XOFF`) & `512-GPU` TCO Impact (`-$4.96M`)**:
   - Configure **`ECN K_min = 150 KB` and `K_max = 600 KB` (`8×` below `PFC XOFF = 1,250 KB`)** so `DCQCN` throttles senders smoothly before lossless `PFC` pause frames ever fire, backed by a **`200 ms` hardware PFC Watchdog**.
   - On a `512× H200` cluster, a **2-Tier Rail-Optimized `RoCEv2` fabric with `NCCL PXN` (`88.5%` 1-hop Leaf closure)** cuts network BOM by **`-46.9%` (`$3.20M → $1.70M`)** while rescuing **`48× H200` (`$3.46M`)** from communication stalls (**`$4.96M` total 3-year savings**).

| Core Metric (`512× H200` Cluster · `400G` Fabric) | ⛔ Unoptimized RoCEv2 (`ACS=ON` + Static ECMP + Raw PFC) | 💎 3-Tier `InfiniBand NDR` Fat-Tree | ✅ **2-Tier Rail-Optimized `RoCEv2 + NCCL PXN + GPUDirect + DCQCN`** | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **400G Collective Bus Bandwidth (`busbw`)** | `12.8 GB/s` | **`47.4 GB/s`** (`94.8%` line rate) | **`46.8 GB/s` (`93.6%` line rate, `3.66×` over ACS=ON)** | **Matches `98.7%` of IB NDR speed** |
| **Congestion Control & Deadlock Safety** | Frequent PFC pause storms | Native credit-based lossless | **`ECN 150–600KB << PFC 1,250KB` + `200ms Watchdog` + `DLB`** | **Zero pause storms or deadlocks** |
| **Network BOM & 3-Year Total Savings** | Wastes `48× H200` (`$3.46M`) | `$3.20M` switch/optic BOM | **`$1.70M` BOM (`-$1.50M`) + Rescues `48 GPUs` (`$3.46M`)** | **Saves `$4.96M` over 3 years** |

---

## ✅ 2. Pre-Production Checklist

- [ ] **Disable `PCIe ACS` in BIOS and verify `nvidia-peermem`** so `nccl-tests` `All-Reduce busbw = algbw × 2(N-1)/N >= 45.0 GB/s`;
- [ ] **Set `ECN K_min (150 KB) << K_max (600 KB) << PFC XOFF (1,250 KB)`** and enable the **`200 ms` PFC Watchdog**;
- [ ] **Use `Rail-Optimized` Leaf-Spine wiring with `NCCL PXN`** and dynamic load balancing (`DLB` / `Packet Spraying`).
