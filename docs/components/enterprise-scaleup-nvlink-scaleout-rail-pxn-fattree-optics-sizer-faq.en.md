# Enterprise AI Fabric Topology, `Rail-Optimized + NCCL PXN` vs. `Fat-Tree` Routing & Optical/Copper (`DAC / AEC / LPO / DSP`) BOM Sizer Guide (`#748`)

> **Language / 语言**: [简体中文](./enterprise-scaleup-nvlink-scaleout-rail-pxn-fattree-optics-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/scaleup-nvlink-scaleout-rail-pxn-fattree-optics-sizer-lab.html) · [🧮 Interactive HTML Sizer](../reports/enterprise-scaleup-nvlink-scaleout-rail-pxn-fattree-optics-sizer.html) · [🃏 7-Card 4:5 Visual Report](../reports/enterprise-scaleup-nvlink-scaleout-rail-pxn-fattree-optics-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_scaleup_nvlink_scaleout_rail_pxn_fattree_optics_sizer/run.py)

![Enterprise Scale-Up NVLink & Scale-Out Rail-Optimized PXN Fat-Tree Optical BOM Sizer Summary](../../assets/svg/enterprise-scaleup-nvlink-scaleout-rail-pxn-fattree-optics-sizer-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

When designing a `64`- to `1,024`-GPU AI cluster (e.g., `512× H200` across `64` 8-GPU nodes with `512× 400G/800G` RDMA NICs), Cloud & AI Solution Architects can cut fabric CapEx by **`41.6%–56.3%`** while lifting `All-to-All` `busbw` to **`95.6%` line rate** through three architectural decisions:

1. **`8-Rail Optimized` Topology + `NCCL PXN (PCIe × NVLink)` Cuts Cross-Spine Traffic by `-78.4%`**:
   - Instead of cabling all 8 NICs of a server into a single Top-of-Rack switch, **Rail-Optimized** connects `NIC-k` of every node to the same `Rail-k Leaf` switch (`1.8 µs` single-hop for same-rank collectives).
   - For cross-rail traffic (`Node A GPU0 → Node B GPU3` in MoE `All-to-All` and `PD KV` transfers), **`NCCL PXN`** routes packets intra-node over **`900 GB/s NVLink`** to `Node A GPU3/NIC3` first, then exits onto `Rail-3 Leaf` for a single-hop delivery—eliminating **`78.4%` of Spine traversal** and lifting `512`-GPU `All-to-All` `busbw` from `24.2 GB/s` to **`47.8 GB/s` (`1:1`) / `45.8 GB/s` (`2:1`)**.
2. **4-Tier Copper/Optical Media Hierarchy (`DAC ≤2.5m` · `AEC 2.5–7m` · `LPO ≤30m` · `DSP >30m`)**:
   - Replacing an all-DSP optical BOM (`$3.85M`, `34.6 kW`, `18.4` link flaps/yr) with **in-rack passive `DAC` (`0W`), adjacent-rack `AEC` (`3.5W`), and Leaf-Spine `LPO` (`4.8W`)** cuts optical power by **`-47.4%`**, reduces annual link-flap outages by **`-68.5%`**, and lowers `512`-GPU fabric BOM by **`-$1.60M (-41.6%)`** (`$2.24M` at `1:1`, or **`$1.68M (-56.3%)`** at `2:1` with `PXN`).

---

## 📊 2. 4-Way Fabric Topology & Media BOM Comparison Matrix (`512× H200`)

| Metric | 1. Legacy Rack-ToR (`2:1`)<br>+ All-`DSP` Optics (No PXN) | 2. Standard `1:1 Fat-Tree`<br>+ All-`DSP` Optics | 3. `1:1 Rail-Optimized + PXN`<br>+ **Hybrid `DAC/AEC/LPO`** | 4. `2:1 Rail-Optimized + PXN`<br>**+ Hybrid `DAC/AEC/LPO` (Serving/RL)** |
| :--- | :---: | :---: | :---: | :---: |
| **Switch Count (`64-Port 400G`)** | `12 Leaf + 4 Spine = 16` | `16 Leaf + 8 Spine = 24` | **`16 Leaf + 8 Spine = 24`** | **`12 Leaf + 4 Spine = 16 (-33.3%)`** |
| **Cross-Spine Traffic Share** | `87.5%` *(Congested)* | `87.5%` | **`18.9%` (`-78.4%` via `PXN`)** | **`18.9%` (`Zero` Spine Bottleneck)** |
| **512-GPU `All-to-All` `busbw`** | `24.2 GB/s` (`48.4%`) ❌ | `42.8 GB/s` (`85.6%`) | **`47.8 GB/s` (`95.6%`)** ✅ | **`45.8 GB/s` (`91.6%`)** ✅ |
| **Transceiver Power (`kW`) & Flaps/Yr** | `26.8 kW` / `14.2` flaps | `34.6 kW` / `18.4` flaps | **`18.2 kW (-47.4%)` / `5.8` flaps** | **`12.4 kW (-64.2%)` / `4.1` flaps** |
| **Network Hardware CapEx (`USD`)** | `$2,980,000` | `$3,845,000` | **`$2,243,000` (Saves `$1.60M`)** | **`$1,680,000` (Saves `$2.17M`)** |
| **3-Year Network + Straggler Cost** | `$8,924,000` | `$5,612,000` | **`$3,496,000`** | **`$3,185,000`** |

---

## ✅ 3. Pre-Production Architect Checklist

- [ ] **Size 2-Tier Non-Blocking Leaf-Spine Capacity via $G_{\max} = k^2 / 2$** (`2,048` GPUs on 64-port switches; `8,192` GPUs on 128-port switches).
- [ ] **Enable `NCCL_PXN_DISABLE=0`** so cross-rail traffic hops across intra-node `NVLink` before entering the target rail's Leaf switch.
- [ ] **Enforce Copper-First Cabling**: `DAC` in-rack (`≤2.5m`), `AEC` across adjacent liquid-cooled racks (`≤7m`), and `LPO` for short Leaf-Spine runs (`≤30m`).
