# Enterprise AI Cluster RDMA Network Topology (`8-Rail Optimized + NCCL PXN` vs. `3-Tier Fat-Tree` vs. `2:1 Oversubscribed`) & Tiered Optical BOM Sizer (#847)

> **Executive Summary (3-Minute Read)**: Designing the RDMA fabric for a **`1,024× H200` (`128`-node, `8× 400Gbps` NICs/node) AI cluster** exposes two costly extremes: **(1) Cloud-Style `2:1` Oversubscribed Spine-Leaf**—which halves uplink Spine capacity, throttling multi-node `All-to-All` and `FSDP` `busbw` down to **`24.8 GB/s` (`49.6%` line rate)** and stranding **`112× H200` (`$8.06M`) of GPU compute**; or **(2) Traditional Node-Aligned `3-Tier Non-Blocking Clos Fat-Tree` with `100%` Pluggable `DSP` Optics**—which inflates network switch and transceiver BOM to **`$6.40M`**. By architecting a **High-Radix 2-Tier `8-Rail Optimized` Fabric + `NCCL PXN` (NVSwitch-Assisted Cross-Rail Forwarding) + `75% DAC/AEC/LPO` Distance-Tiered Interconnects**—connecting `NIC #i` across nodes to a dedicated `Rail-i Leaf` switch and routing cross-rail packets over intra-node `900 GB/s NVSwitch` first so they exit on the destination rail's Leaf switch in a single hop—enterprises keep **`88.5%` of collective traffic within 1-hop Rail Leaf switches**, sustain **`46.8 GB/s` (`93.6%` line rate) `busbw`**, slash network BOM by **`-46.9%` (`$6.40M → $3.40M`, saving `$3.00M`)**, and reclaim **`112× H200` (`$8.06M`) of stranded compute (`-$11.06M` total 3-year impact)**.

![Enterprise RDMA Topology 8-Rail Optimized + NCCL PXN vs Fat-Tree Sizer](../../assets/svg/enterprise-rdma-rail-optimized-vs-fattree-pxn-optical-bom-sizer-faq-summary.svg)

---

## 1. Executive Summary Card: 3-Topology Comparison Matrix (`1,024× H200`)

| Dimension | ⛔ `2:1` Oversubscribed Spine-Leaf | ⚠️ Node-Aligned `3-Tier Fat-Tree` (All-DSP) | ✅ 2-Tier `8-Rail Optimized + NCCL PXN + Tiered Optics` (Target) | Architectural Gain & Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **1-Hop Intra-Leaf Traffic Share** | `12.5%` (`87.5%` traverses Spine) | `25.0%` | **`88.5%` (Same-rank native 1-hop + `NCCL PXN` cross-rail 1-hop)** | Cuts Spine traffic load by **`7.7×`** |
| **Multi-Node `NCCL busbw`** | `24.8 GB/s` (`49.6%` line rate) | `46.2 GB/s` (`92.4%` line rate) | **`46.8 GB/s` (`93.6%` line rate, lowest hop latency)** | Exceeds `45.0 GB/s` Day-0 gate |
| **Stranded GPU Compute** | **`112× H200` (`$8.06M` wasted)** | `0× H200` | **`0× H200` (`112× H200` reclaimed vs. `2:1` fabric)** | Zero uplink congestion stalls |
| **Network Switch & Optics BOM** | `$2.90M` (`+$8.06M` compute loss) | **`$6.40M`** (`100%` DSP optics + Core tier) | **`$3.40M` (`-$3.00M / -46.9%` BOM saved via 2-tier + `75%` DAC/AEC/LPO)** | **`-$11.06M` combined 3-Yr impact** |

---

## 2. Companion Interactive Tools & Reproducible Model

- 📱 **462nd Interactive H5 Learning Lab**: [`docs/h5/rdma-rail-optimized-vs-fattree-pxn-optical-sizer-lab.html`](../h5/rdma-rail-optimized-vs-fattree-pxn-optical-sizer-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-rdma-rail-optimized-vs-fattree-pxn-optical-bom-sizer.html`](../reports/enterprise-rdma-rail-optimized-vs-fattree-pxn-optical-bom-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-rdma-rail-optimized-vs-fattree-pxn-optical-bom-sizer-cards.html`](../reports/enterprise-rdma-rail-optimized-vs-fattree-pxn-optical-bom-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_rdma_rail_optimized_vs_fattree_pxn_optical_bom_sizer/run.py`](../../experiments/enterprise_rdma_rail_optimized_vs_fattree_pxn_optical_bom_sizer/run.py)
