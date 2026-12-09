# Enterprise AI High-Speed Fabric Bible: Scale-Up (`NVLink / NVSwitch / NVL72`) vs. Scale-Out (`InfiniBand` vs. `RoCEv2 / UEC`), `GPUDirect RDMA` Zero-Copy, `PFC+ECN+DCQCN` Buffer Math & `algbw/busbw` Validation Guide (`#892`)

> 🌐 **Language**: **[简体中文 (`enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-faq.md`)](enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#507`)**: **[Open NVLink vs. IB/RoCEv2, GPUDirect PIX, PFC/ECN Buffer & busbw Converter H5 Lab](../h5/ai-fabric-nvlink-ib-rocev2-gpudirect-busbw-892-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-sizer.html](../reports/enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-cards.html](../reports/enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-cards.html)**
> 🔗 **Related Deep Dives**: [InfiniBand vs. RoCEv2 Selection](ib-vs-ethernet-roce-selection-faq.en.md) · [PD Disaggregation & KV RDMA Math (`#890`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq.en.md) · [TP/PP/DP/EP Parallelism (`#891`)](enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-faq.en.md)

![Enterprise AI High-Speed Fabric NVLink vs IB/RoCEv2, GPUDirect RDMA & busbw Summary](../../assets/svg/enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-faq-summary.svg)

---

## 📌 Executive Summary (3-Minute Takeaways)

1. **Scale-Up (`NVLink / NVSwitch`) vs. Scale-Out (`InfiniBand / RoCEv2`) Has an `18×` Bandwidth Cliff**:
   - **Scale-Up (`900–1,800 GB/s @ 0.6 μs`)** carries **`TP` (`122–160` All-Reduces/token)** and intra-rack **`NVL72 Expert-EP`**.
   - **Scale-Out (`50–100 GB/s @ 2–5 μs` over `400G/800G` IB or RoCEv2)** carries **`FSDP2/DP`, `PP`, overlapped `DeepEP`, and PD KV `RDMA Write`s**.
2. **Fix the #1 Silent Throughput Killer: BIOS `PCIe ACS = On` (`-72.6%` `busbw` Collapse)**:
   - Leaving PCIe Access Control Services (`ACS=On`) in BIOS forces GPU-to-NIC DMA out of `PIX` P2P into `SYS` CPU Root Complex bounce, collapsing `400G` `nccl-tests` `busbw` from **`46.8 GB/s` (`93.6%` line rate)** to **`12.8 GB/s`**.
3. **Lossless RoCEv2 Golden Inequality: $\text{ECN } K_{\min}(150\text{KB}) \ll K_{\max}(320\text{KB}) < \text{PFC } X_{\text{off}}(520\text{KB})$**:
   - Triggers smooth DCQCN rate pacing at `150 KB` long before `520 KB` emergency PFC pause frames, achieving **`0.0%` PFC deadlocks**, **`46.8 GB/s` `busbw`**, **`-$2.84M` (`-42.0%`) network CapEx vs. InfiniBand**, and reclaiming **`96× H200` (`$6.91M`)** of stalled compute across a `512× H200` cluster.

| Core Decision Metric (`512× H200` 8-Rail AI Fabric) | ⛔ Anti-Pattern: BIOS `ACS=On` + Unoptimized Static-ECMP RoCEv2 | 💎 Option A: `400G InfiniBand NDR` (Quantum-2 + SHARP) | ✅ Option B (Recommended): `8-Rail RoCEv2 + GPUDirect PIX + ECN<PFC + NCCL PXN/Spray` | Architectural Impact |
| :--- | :--- | :--- | :--- | :--- |
| **Cross-Node `All-Reduce busbw`** | `12.8 GB/s` (`SYS` host bounce + PFC storms) | `48.2 GB/s` (`96.4%` line rate) | **`46.8 GB/s` (`93.6%` line rate, `<3%` gap vs. IB)** | **`3.66×` higher effective bandwidth** |
| **GPU-to-GPU RDMA Latency** | `28.5 μs` | `1.8 μs` | **`2.6 μs` (Zero-CPU kernel bypass)** | **`10.96×` lower latency** |
| **Annual PFC Deadlock Incidents** | `14.2%` | `0.0%` (Credit flow control) | **`0.0%` (`ECN 150KB` early marking + `200ms Watchdog`)** | **Zero lossless Ethernet deadlocks** |
| **Network BOM CapEx (Switches + Optics)** | `$3.92M` (wastes `96× H200 = $6.91M` compute) | `$6.76M` | **`$3.92M` (`75% DAC/AEC/LPO` copper/linear optics mix)** | **Saves `$2.84M (-42.0%)` vs. IB + `$6.91M` GPUs** |

---

## Q1: Switch Buffer Watermark & Headroom Math (`PFC + ECN + DCQCN`)

$$B_{\text{hdrm, min}} = 2 \times \text{RTT}_{\text{hop}} \times BW_{\text{port}} + \text{MTU} = 2 \times 1,800\text{ ns} \times 50\text{ B/ns} + 4.2\text{ KB} \approx \mathbf{184.2\text{ KB}}$$

- **`ECN K_min = 150 KB`**, **`ECN K_max = 320 KB` ($P_{\max}=20\%$)**: Early congestion marking throttles sender NICs smoothly via DCQCN.
- **`PFC X_off = 520 KB`**, **`X_on = 380 KB`**, **`Headroom = 320 KB`**: Absorbs all in-flight packets during pause propagation with zero tail-drop loss.
- **`Hardware PFC Watchdog = 200 ms`**: Automatically flushes wedged queues to prevent pause-frame backpressure from cascading into Spine switches.

---

## Q2: `nccl-tests` `algbw` to `busbw` Exact Conversion Formulas

$$\text{busbw}_{\text{AllReduce}} = \text{algbw} \times \frac{2(N - 1)}{N}, \qquad \text{busbw}_{\text{AllToAll / AllGather / ReduceScatter}} = \text{algbw} \times \frac{N - 1}{N}$$

For $N = 64$ GPUs on `400GbE` (`50.0 GB/s` line rate), measuring `algbw = 23.77 GB/s` on `all_reduce_perf` yields:

$$\text{busbw} = 23.77 \times \frac{126}{64} = \mathbf{46.80\text{ GB/s}} \quad (\mathbf{93.6\%}\text{ line-rate efficiency})$$

---

## ✅ Production Readiness Checklist

- [ ] **Verify `PIX` in `nvidia-smi topo -m`**: Disable `PCIe ACS` in BIOS on every GPU server before cluster burn-in;
- [ ] **Enforce $\text{ECN } K_{\min}(150\text{KB}) \ll \text{PFC } X_{\text{off}}(520\text{KB})$ + `200ms Watchdog`** across all Leaf/Spine ports;
- [ ] **Enable `NCCL PXN` (`NCCL_PXN_DISABLE=0`)** on 8-Rail topologies so `88.5%` of cross-node traffic closes in a single Leaf hop;
- [ ] **Gate Day-0 Acceptance on `busbw ≥ 45.0 GB/s`** (`90%+` of `400G` line rate) across all nodes.
