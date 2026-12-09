# Enterprise 8-GPU `HGX (H200/B200)` vs. Multi-Node `RDMA` vs. Rack-Scale `GB200/GB300 NVL72` Supernode Selection, `>45kW DLC` Cooling Threshold & Dual-36-GPU `IMEX` Fault-Domain Sizer (`#899`)

> 🌐 **Language**: **[简体中文 (`enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-899-faq.md`)](enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-899-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#514`)**: **[Open 8-GPU HGX vs. Multi-Node RDMA vs. GB200 NVL72 & 45kW DLC H5 Lab](../h5/hgx-vs-multinode-rdma-vs-gb200-nvl72-899-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-899-sizer.html](../reports/enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-899-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-899-cards.html](../reports/enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-899-cards.html)**
> 🔗 **Related Deep Dives**: [TP/PP/DP/EP Parallelism (`#891`)](enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-faq.en.md) · [NVLink vs. IB/RoCEv2 Fabric (`#892`)](enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-faq.en.md) · [Heterogeneous GPU Fleet (`#896`)](enterprise-heterogeneous-gpu-b200-h200-h100-l40s-mi325x-pd-896-faq.en.md)

![Enterprise 8-GPU HGX vs Multi-Node RDMA vs GB200 NVL72 Supernode Summary](../../assets/svg/enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-899-faq-summary.svg)

---

## 📌 Executive Summary (3-Minute Takeaways)

1. **Eliminating the `18×` Inter-Node Bandwidth Cliff for `671B–1T+` Sparse MoE**:
   - Crossing an 8-GPU `HGX` chassis drops per-GPU bandwidth `18×` (`900–1,800 GB/s` NVLink $\rightarrow$ `50–100 GB/s` RDMA).
   - **`GB200 NVL72`** unites **72 Blackwell GPUs (`13.5 TB HBM3e`, `130 TB/s` aggregate NVLink 5)** over passive copper backplanes, slashing MoE `All-to-All` latency **`14.12×` (`480 μs → 34 μs`)** and lifting per-GPU throughput **`4.57×` (`1,850 → 8,450 tok/s/GPU`)**.
2. **Facility Power & Cooling Hard Boundary (`45 kW / Rack` Air vs. `132 kW / Rack` Direct Liquid Cooling)**:
   - Data centers with **`< 45 kW / rack`** must deploy air-cooled **8-GPU `HGX H200 / MI325X`** (`10.5–15 kW/node`) with `DeepEP` two-microbatch overlap.
   - Facilities equipped with **`132 kW / rack` cold-plate Direct Liquid Cooling (`DLC`, `PUE 1.11`)** can replace `128× H200` (`$9.22M`) with **`36× GB200` (`$3.62M`, saving `$5.60M / -60.7%` over 3 years)**.
3. **Blast-Radius Rule: Partition `NVL72` into Dual `36-GPU IMEX` Fault Domains** so a single tray or NVLink fault never takes down all 72 GPUs.

| Core Metric (`1,200 QPS @ 671B/1T MoE` Serving) | Option A: Multi-Node `128× H200` (`TP=8×PP=2` Air-Cooled) | Option B: `48× H200` (`DeepEP` Overlapped `400G RDMA`) | ✅ Option C (DLC Flagship): `36× GB200` (`NVL72` Dual-36 Clique + `NVFP4` + `132kW DLC`) | Architectural Impact |
| :--- | :--- | :--- | :--- | :--- |
| **Unified NVLink Memory Domain** | `8 GPUs = 1.13 TB` | `8 GPUs = 1.13 TB` | **`72 GPUs = 13.5 TB HBM3e` (`1.8 TB/s/GPU` copper spine)** | **`12×` larger Scale-Up domain** |
| **MoE `All-to-All` Step Latency** | `480.0 μs` | `110.0 μs` (exposed) | **`34.0 μs` (`14.12×` faster)** | **Zero inter-node NIC bottleneck** |
| **Streaming `P99 ITL` & Per-GPU TPS** | `16.4 ms` / `1,850 tok/s` | `11.2 ms` / `4,610 tok/s` | **`6.8 ms` / `8,450 tok/s/GPU` (`4.57×` higher)** | **Sub-7ms ultra-fast streaming** |
| **Fleet Size & 3-Year Total TCO** | `128× H200` (**`$9.22M`**) | `48× H200` (`$3.98M`) | **`36× GB200` (`$3.62M`, `PUE 1.11`)** | **Saves `$5.60M (-60.7%)`** |

---

## ✅ Production Readiness Checklist

- [ ] **Enforce the `45 kW/rack` facility gate**: Never order `132 kW` `NVL72` racks into legacy air-cooled rooms without verified CDU N+1 liquid loops;
- [ ] **Split each `NVL72` rack into two isolated `36-GPU IMEX` domains** via `NMX-C` and Kubernetes `DRA`;
- [ ] **Exploit the `546 GB/s NVLink-C2C` Grace CPU LPDDR5X memory pool** for zero-PCIe-bottleneck L2 KV caching.
