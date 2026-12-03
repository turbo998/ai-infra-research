# Enterprise AI High-Speed Fabric Architecture Guide: `Scale-Up (NVLink 4/5 / NVSwitch / MNNVL)` vs. `Scale-Out (400G/800G InfiniBand vs. RoCEv2 Spectrum-X / UEC)`, `GPUDirect RDMA` Zero-Copy Path, `PFC+ECN+DCQCN` Buffer Math & `algbw/busbw` Acceptance Standards (`#742`)

> **Language / 语言**: [简体中文](./enterprise-scaleup-nvlink-vs-scaleout-ib-rocev2-gpudirect-dcqcn-busbw-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/scaleup-nvlink-vs-scaleout-ib-rocev2-gpudirect-dcqcn-busbw-lab.html) · [🧮 Interactive HTML Sizer](../reports/enterprise-scaleup-nvlink-vs-scaleout-ib-rocev2-gpudirect-dcqcn-busbw-sizer.html) · [🃏 7-Card 4:5 Visual Deck](../reports/enterprise-scaleup-nvlink-vs-scaleout-ib-rocev2-gpudirect-dcqcn-busbw-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_scaleup_nvlink_vs_scaleout_ib_rocev2_gpudirect_dcqcn_busbw_sizer/run.py)

![Scale-Up NVLink vs Scale-Out IB/RoCEv2 GPUDirect RDMA & DCQCN Sizer Summary](../../assets/svg/enterprise-scaleup-nvlink-vs-scaleout-ib-rocev2-gpudirect-dcqcn-busbw-sizer-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

When designing a **`512× H200 / B200` AI cluster (`64` 8-GPU nodes with `8× 400G/800G RDMA` NICs per node in a `1:1` Rail-Optimized Leaf-Spine fabric)** for hybrid post-training and `PD-Disaggregated + Wide-EP MoE` inference, Cloud & AI Solution Architects must enforce three non-negotiable physical laws:

1. **The `18×` Bandwidth Gap Between Scale-Up (`NVLink`) and Scale-Out (`RDMA`) Dictates Parallelism Boundaries**:
   - **Scale-Up (`NVLink 4` `900 GB/s` / `NVLink 5` `1,800 GB/s` bidirectional, `~0.6–1.2 µs` latency)** is built for high-frequency synchronous **`TP` (`160` `AllReduce` barriers per token)** and rack-scale **`MNNVL Wide-EP`**.
   - **Scale-Out (`400G/800G IB or RoCEv2`, `50–100 GB/s` unidirectional per NIC, `~2.0–4.5 µs` latency)** has **`18×` lower bandwidth**. Spanning `TP=16` across two nodes over `400G` RDMA adds `+28.4 ms/token` of collective stall. **Rule**: Lock `TP` strictly inside the Scale-Up NVLink domain; run only `DP / FSDP / PP / Async EP All-to-All / PD KV Transfer` across Scale-Out RDMA.
2. **The `#1` `GPUDirect RDMA` Killer: Leaving `PCIe ACS` Enabled in Server BIOS (`-71.4%` Bandwidth Collapse)**:
   - On an 8-GPU server with `4× PCIe Gen5 Switches`, true `GPUDirect RDMA` (`PIX` topology + `nvidia-peermem`) streams directly between GPU HBM3e and NIC DMA engines at **`48.2 GB/s` (`96.4%` line rate)**.
   - If BIOS **`PCIe ACS (Access Control Services)`** remains enabled, every P2P transaction detours through the **CPU Root Complex and Host DDR5 (`PHB/SYS`)**, collapsing per-NIC `busbw` by **`-71.4%` (`48.2 → 13.8 GB/s`)** and inflating `MoE All-to-All` latency `3.85×`.
3. **Lossless RoCEv2 Buffer Watermark Math (`ECN K_min = 160 KB << K_max = 640 KB << PFC XOFF = 2,400 KB`) + Dual-DSCP Isolation + Packet Spraying (`Spectrum-X / UEC`)**:
   - Replaces static 5-tuple ECMP and pure-PFC pause storms with **`1:1 Rail-Optimized` topology + adaptive packet spraying/DLB + early ECN marking (`15×` below PFC XOFF) + Dual-DSCP QoS (`TC6 DSCP 46` for `MoE All-to-All`, `TC3 DSCP 26` for bulk `PD KV Transfer`)**.
   - Delivers **`47.6 GB/s` (`95.2%` line rate, reaching `98.3%` of InfiniBand NDR)** on `512` GPUs with **`0` PFC deadlocks**, cutting fabric CapEx by **`-44.2%` (`-$1.84M` vs. IB NDR)** and recovering **`118× H200` worth of stranded compute (`$7.30M` 3-year savings vs. unoptimized RoCEv2)**.

---

## 🔍 2. Core Architect Q&A & Whiteboard Formulas

### Q1: How Do You Hand-Calculate Switch `PFC Headroom` and `ECN (K_min, K_max)` Watermarks?

1. **Minimum Lossless `PFC Headroom` Formula**:
   $$\text{Headroom}_{\text{min}} = 2 \times \text{RTT}_{\text{cable+phy+mac}} \times BW_{\text{port}} + 2 \times \text{MTU}$$
   At `400 Gbps` ($50\text{ B/ns}$) and $\text{RTT} = 3,200\text{ ns}$ with `4,224 B` MTU, $\text{Headroom}_{\text{min}} = 328.4\text{ KB}$. Setting **`PFC XOFF = 2,400 KB`** (with `384 KB` dedicated headroom) and **`PFC XON = 1,800 KB`** guarantees zero buffer drops during pause propagation.
2. **Golden `ECN << PFC` Ordering**:
   - **`ECN K_min = 160 KB`** (`3.2 µs` queue depth, `6.7%` of `XOFF`): Starts probabilistic `CE` marking so `DCQCN` trims sender rate before queues build.
   - **`ECN K_max = 640 KB`** (`26.7%` of `XOFF`): Reaches `100%` `ECN` marking well below `2,400 KB`, preventing `PFC` pause propagation across Spine switches.

---

### Q2: How Do You Convert `nccl-tests` `algbw` to `busbw` for Day-0 Cluster Acceptance?

- **`AllReduce`**: $\text{busbw} = \text{algbw} \times \frac{2(N - 1)}{N}$ (`≥ 380 GB/s` on intra-node NVLink 4; `≥ 45.0 GB/s` per `400G` rail).
- **`All-to-All / ReduceScatter / AllGather`**: $\text{busbw} = \text{algbw} \times \frac{N - 1}{N}$ (`≥ 42.5–45.0 GB/s` per `400G` rail across `512` GPUs).
- **`P2P RDMA Write (`ib_write_bw`)`**: $\text{busbw} = \text{algbw} \times 1.0$ (`≥ 47.5 GB/s` per `400G` port).

---

## 📊 3. Quantitative `512× H200` Fabric Comparison Matrix

| Metric | 1. Unoptimized RoCEv2<br>(`ACS-On + Static ECMP + Pure PFC`) | 2. Tuned Standard RoCEv2<br>(`Rail + DCQCN + Flowlet DLB`) | 3. InfiniBand NDR 400G<br>(`Quantum-2 + SHARPv3`) | 4. AI Ethernet RoCEv2 (`#742`)<br>**(`1:1 Rail + Spraying + Dual-DSCP`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Per-NIC `GPUDirect` `busbw`** | `13.8–21.4 GB/s` ❌ | `43.5 GB/s` (`87.0%`) | `48.4 GB/s` (`96.8%`) | **`47.6 GB/s` (`95.2%` line rate)** |
| **512-GPU `MoE All-to-All` `busbw`** | `16.2 GB/s` ❌ | `39.8 GB/s` | `46.2 GB/s` | **`45.1 GB/s` (`2.78×` over baseline)** |
| **`PD KV Transfer` `P99` Tail Latency** | `42.0 ms` ❌ *(PFC storm)* | `6.8 ms` | `3.9 ms` | **`4.1 ms` (`TC6/TC3` isolated)** |
| **Stranded Compute (Equiv. H200s)** | `142× H200` lost (`27.7%`) | `38× H200` lost | `16× H200` lost | **`24× H200` (`118` H200s recovered)** |
| **Switch + Optics Fabric CapEx** | `$1,920,000` | `$2,180,000` | `$4,160,000` | **`$2,320,000` (`-44.2%` vs. IB)** |
| **3-Year Total Fabric + Stall Cost** | `$11,184,648` | `$4,659,272` | `$5,203,904` | **`$3,885,856` (Saves `$1.32M` vs. IB / `$7.30M` vs. Base)** |

---

## ✅ 4. Pre-Production Architect Checklist

- [ ] **Verify `PIX` in `nvidia-smi topo -m`**: Disable BIOS `PCIe ACS` and load `nvidia-peermem` so every GPU-to-NIC path stays on the local PCIe Gen5 switch.
- [ ] **Enforce `ECN K_min (160KB) << K_max (640KB) << PFC XOFF (2,400KB)` + `200ms PFC Watchdog`**.
- [ ] **Separate `MoE All-to-All` (`DSCP 46 / TC6`) from `PD KV Transfer` (`DSCP 26 / TC3`)**.
- [ ] **Gate Day-0 Acceptance on `busbw` (`>=90%` line rate for `AllReduce`, `>=85%` for 512-GPU `All-to-All`)**.
