# Enterprise AI High-Speed Fabric (`Scale-Up NVLink/NVSwitch` vs. `Scale-Out InfiniBand NDR/XDR` vs. `RoCEv2/UEC`): `GPUDirect RDMA` Zero-Copy, `PFC+ECN+DCQCN` Buffer Watermark Sizer & `algbw/busbw` Acceptance Guide (#839)

> **Executive Summary (3-Minute Read)**: Building a **`512× H200` (`64` 8-GPU nodes with `8× 400Gbps` NICs/node) enterprise AI cluster** over untuned Ethernet exposes two catastrophic bottlenecks: **(1) BIOS `PCIe ACS` Left Enabled**—which blocks direct GPU-to-NIC peer-to-peer DMA across the PCIe Switch (`PIX`) and routes traffic through CPU Root Complex / System RAM bounce buffers (`SYS`), slashing single-NIC `400G RDMA` throughput by **`-75.4%` (`46.8 → 11.5 GB/s`)**; and **(2) Static 5-Tuple `ECMP` + Pure `PFC` Without Early `ECN` Marking**—where elephant-flow hash collisions trigger **`32.0%` cascading PFC pause storms**, dragging cluster-wide `nccl-tests` All-Reduce `busbw` down to **`26.5 GB/s` (`53.0%` line rate)** and stranding **`96× H200` (`$6.91M`) of idle GPU compute**. By deploying a **3-Layer Lossless AI Ethernet Architecture**—(1) **`GPUDirect RDMA` Zero-Copy Gate** (`ACS=Disabled` + `nvidia-peermem` + `1:1` PCIe Switch `PIX` affinity delivering `46.8 GB/s` P2P), (2) **`ECN-First, PFC-Last` Switch Buffer Watermarks** ($\text{ECN } K_{\min}\;(150\text{ KB}) \ll K_{\max}\;(320\text{ KB}) < \text{PFC } X_{\text{off}}\;(520\text{ KB})$ + `DSCP-48` CNP priority + `100ms` hardware `PFC Watchdog` = **`0.0%` pause storms**), and (3) **8-Rail Leaf-Spine + Adaptive Packet Spraying with NIC Out-of-Order (`OOO`) Placement**—enterprises lift multi-node `busbw` **`1.76×` to `46.6 GB/s` (`93.2%` line rate)**, save **`$2.84M` (`-42.0%`) in network BOM** versus InfiniBand NDR (`$3.92M` vs. `$6.76M`), and reclaim **`96× H200` (`$6.91M`) of stranded GPU compute**.

![Enterprise AI Fabric NVLink vs IB vs RoCEv2, GPUDirect RDMA, PFC/ECN/DCQCN & busbw Sizer](../../assets/svg/enterprise-ai-network-nvlink-ib-rocev2-gpudirect-pfc-ecn-dcqcn-busbw-sizer-faq-summary.svg)

---

## 1. Executive Summary Card: Scale-Up vs. Scale-Out Interconnect Matrix

| Fabric Tier / Protocol | Bandwidth & Latency | Primary Collectives Served | Architectural Role & Guardrail |
| :--- | :--- | :--- | :--- |
| **Scale-Up: Intra-Node `NVLink 4/5 + NVSwitch`** | **`900 GB/s` (`H200`) / `1,800 GB/s` (`B200`)** · **`~1.2 μs`** | Intra-node `TP` (`2L` All-Reduce) & intra-rack `EP` | **Mandatory domain for all high-frequency Tensor Parallelism (`TP≤8` or `NVL72`)** |
| **Scale-Out Option A: `InfiniBand NDR (400G) / XDR (800G)`** | **`50 / 100 GB/s/NIC`** · **`~1.8 μs`** (Link-layer credits + `SHARPv3`) | Multi-node `DP/FSDP2`, `PP`, `DeepEP All-to-All` | **Preferred for `≥1,000-GPU` synchronous pre-training (`$6.76M` BOM for 512 GPUs)** |
| **Scale-Out Option B: `AI Ethernet RoCEv2 / Spectrum-X / UEC`** | **`50 / 100 GB/s/NIC`** · **`~2.8–4.5 μs`** (8-Rail + Spraying + `DCQCN`) | Multi-node post-training, MoE `EP`, **PD Disaggregation KV RDMA** | **Preferred for `≤512–1,024 GPUs` (`93.2%` `busbw`, `$3.92M` BOM = `-$2.84M / -42.0%` saved)** |
| **Host Bus: `PCIe Gen5 x16` (`PIX` vs. `SYS`)** | **`64 GB/s` unidirectional** (`46.8 GB/s` RDMA vs. `11.5 GB/s` if `ACS=On`) | `GPUDirect RDMA` NIC-to-HBM P2P & Host DDR5 KV swap | **Must disable BIOS `PCIe ACS` and verify `PIX` topology in `nvidia-smi topo -m`** |

---

## 2. Companion Interactive Tools & Reproducible Model

- 📱 **Interactive H5 Learning Lab**: [`docs/h5/nvlink-ib-rocev2-gpudirect-pfc-dcqcn-busbw-sizer-lab.html`](../h5/nvlink-ib-rocev2-gpudirect-pfc-dcqcn-busbw-sizer-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-ai-network-nvlink-ib-rocev2-gpudirect-pfc-ecn-dcqcn-busbw-sizer.html`](../reports/enterprise-ai-network-nvlink-ib-rocev2-gpudirect-pfc-ecn-dcqcn-busbw-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-ai-network-nvlink-ib-rocev2-gpudirect-pfc-ecn-dcqcn-busbw-sizer-cards.html`](../reports/enterprise-ai-network-nvlink-ib-rocev2-gpudirect-pfc-ecn-dcqcn-busbw-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_ai_network_nvlink_ib_rocev2_gpudirect_pfc_ecn_dcqcn_busbw_sizer/run.py`](../../experiments/enterprise_ai_network_nvlink_ib_rocev2_gpudirect_pfc_ecn_dcqcn_busbw_sizer/run.py)
