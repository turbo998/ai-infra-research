# Enterprise AI High-Speed Interconnect Guide: Scale-Up (`NVLink 4/5 & NVSwitch`) vs. Scale-Out (`InfiniBand NDR/XDR` vs. `RoCEv2`), `GPUDirect RDMA` Zero-Copy, `PFC+ECN+DCQCN` Watermarks & `algbw/busbw` Acceptance (`#933`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-ai-network-scaleup-scaleout-rocev2-busbw-933-faq.md`)](enterprise-ai-network-scaleup-scaleout-rocev2-busbw-933-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#548`)**: **[Open Scale-Up vs Scale-Out Hierarchy, GPUDirect PIX Fix, DCQCN Watermarks & algbw/busbw H5 Lab](../h5/ai-network-scaleup-scaleout-rocev2-busbw-933-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-ai-network-scaleup-scaleout-rocev2-busbw-933-sizer.html](../reports/enterprise-ai-network-scaleup-scaleout-rocev2-busbw-933-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-ai-network-scaleup-scaleout-rocev2-busbw-933-cards.html](../reports/enterprise-ai-network-scaleup-scaleout-rocev2-busbw-933-cards.html)**
> 🔗 **Related H5 Academy**: [06 RDMA, RoCEv2 & NVLink](../h5-academy/06-rdma-roce-nvlink.html?lang=en) · [IB vs. RoCEv2 Reference FAQ](ib-vs-ethernet-roce-selection-faq.en.md) · [Fabric Sizer (`#913`)](enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-faq.en.md)

![Enterprise AI Fabric NVLink vs IB/RoCEv2, GPUDirect RDMA & busbw Sizer Summary](../../assets/svg/enterprise-ai-network-scaleup-scaleout-rocev2-busbw-933-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Scale-Up (`NVLink 4/5`) vs. Scale-Out (`InfiniBand / RoCEv2`) Hierarchy (`18×` Bandwidth Gap)**:
   - **Scale-Up (`900 GB/s` on H200 NVLink 4; `1,800 GB/s` on B200 NVLink 5, `~0.6 μs`)**: Mandatory for latency-bound **Tensor Parallelism (`TP ≤ 8`)** (`122–160` All-Reduces per token);
   - **Scale-Out (`400G = 50 GB/s/NIC`, `8×400G = 400 GB/s/node`, `1.8–3.2 μs`)**: Used strictly for **`FSDP2 / DP / PP`**, overlapped **`DeepEP All-to-All`**, and layer-pipelined **PD KV Cache RDMA Write**.
2. **`GPUDirect RDMA` Zero-Copy (`PIX` vs. `SYS` Bounce)**:
   - Leaving BIOS `PCIe ACS = Enabled` forces peer-to-peer DMA packets through the CPU Root Complex and host DDR5 (`SYS`), collapsing `400G` `All-Reduce busbw` from **`46.8 GB/s` (`93.6%` line rate)** to **`12.8 GB/s` (`-72.6%`)**. Disabling `ACS` and loading `nvidia-peermem` restores full `PIX` zero-copy speed (`3.66×` faster) and reclaims **`48× H200` (`$3.46M`)**.
3. **Lossless `RoCEv2` Watermark Inequality & 2-Tier `Rail-Optimized + NCCL PXN` (`-$1.50M` BOM)**:
   - Enforcing **$\text{ECN } K_{\min}(150\text{ KB}) \ll K_{\max}(600\text{ KB}) \ll \text{PFC } X_{\text{off}}(1,250\text{ KB}) < \text{Headroom}$** + **`200 ms` PFC Watchdog** eliminates pause storms (`0.0%` deadlock), while a **2-tier 8-Rail + `NCCL PXN`** topology closes **`88.5%` of traffic in 1 Leaf hop**, cutting switch/optics BOM by **`-46.9%` (`$3.20M → $1.70M`)** for a combined 3-year gain of **`$4.96M`**.

| Metric (`512× H200` Cluster, `8×400G/node`) | ⛔ Misconfigured (`ACS=On` + Static ECMP + Bad PFC) | 💎 3-Tier `InfiniBand NDR` Fat-Tree | ✅ 2-Tier `8-Rail RoCEv2 + PIX + DCQCN + PXN` | Architect Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **`GPUDirect RDMA` Path** | `SYS / PHB` (CPU RAM bounce) | `PIX` (PCIe Switch direct) | **`PIX` (`ACS=Disabled` + `nvidia-peermem`)** | **Zero CPU/RAM bottleneck** |
| **Multi-Node `All-Reduce busbw`** | **`12.8 GB/s` (`25.6%` line rate)** | `47.5 GB/s` (`95.0%` line rate) | **`46.8 GB/s` (`93.6%` of `50 GB/s` line rate, `3.66×`)** | **Matches `98.5%` of IB NDR** |
| **Network Switch & Optics BOM** | `$2.80M` | `$3.20M` (3-tier IB + optics) | **`$1.70M` (2-tier Rail + in-rack `DAC/AEC`)** | **Saves `$1.50M (-46.9%)` BOM** |
| **3-Year Net Value (BOM + Compute)** | Wastes `48× H200` (`-$3.46M`) | Baseline `$0` | **`+$1.50M` BOM + `+$3.46M` (`48×H200`) = `+$4.96M`** | **Best TCO for `≤1,024` GPUs** |

---

## 💬 2. `algbw` vs. `busbw` Conversion & Buffer Watermark Math

1. **Exact `nccl-tests` Conversion Formulas**:
   $$\text{busbw}_{\text{All-Reduce}} = \text{algbw} \times \frac{2(n - 1)}{n}, \quad \text{busbw}_{\text{All-to-All}} = \text{algbw} \times \frac{n - 1}{n}$$
   - For $n = 64$ GPUs on `400G` (`50 GB/s`), `algbw = 23.77 GB/s` converts to $\text{busbw} = 23.77 \times 1.96875 = \mathbf{46.80\text{ GB/s}}$ (`93.6%` line rate, passing the `≥45.0 GB/s` acceptance gate).

---

## ✅ 3. Pre-Production Checklist

- [ ] Disable BIOS `PCIe ACS`, load `nvidia-peermem`, and verify `PIX` across all 8 GPU-NIC pairs in `nvidia-smi topo -m`;
- [ ] Enforce `ECN K_min (150 KB) << K_max (600 KB) << PFC XOFF (1,250 KB)` and enable the `200 ms` hardware PFC Watchdog.
