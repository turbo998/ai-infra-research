# Enterprise AI Scale-Out Networking (`RoCEv2` vs. `InfiniBand NDR/XDR` vs. `UEC`) Lossless Tuning & `algbw / busbw` Sizing Guide: `PFC + ECN + DCQCN` Watermarks, Adaptive Packet Spraying & 512-GPU BOM

> **Language / 语言**: [简体中文](./enterprise-rocev2-ib-uec-pfc-ecn-dcqcn-algbw-busbw-network-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/rocev2-ib-uec-pfc-ecn-dcqcn-algbw-busbw-network-lab.html) · [🧮 HTML Interactive Sizer](../reports/enterprise-rocev2-ib-uec-pfc-ecn-dcqcn-algbw-busbw-network-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-rocev2-ib-uec-pfc-ecn-dcqcn-algbw-busbw-network-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_rocev2_ib_uec_pfc_ecn_dcqcn_algbw_busbw_network_sizer/README.md)

![Enterprise AI Networking RoCEv2 vs InfiniBand vs UEC Summary](../../assets/svg/enterprise-rocev2-ib-uec-pfc-ecn-dcqcn-algbw-busbw-network-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Read)

| Dimension | Option A: Untuned `400G RoCEv2` (Static 5-Tuple `ECMP` + Default `PFC` Watermarks) | Option B: Proprietary `400G InfiniBand NDR` (`Quantum-2` Credit-Based Flow Control + Adaptive Routing) | Option C (Recommended): **Tuned 8-Rail `400G/800G RoCEv2` (`Spectrum-X / Tomahawk-5 / UEC` Adaptive Packet Spraying + `ECN-First, PFC-Last` + NIC Out-of-Order Placement)** |
| :--- | :--- | :--- | :--- |
| **Target Scenario** | Legacy storage networks repurposed without AI tuning | Ultra-large `>10,000`-GPU frontier pre-training supercomputers | **Enterprise `64–4,096` GPU inference, MoE Wide-EP, PD disaggregation, and post-training clusters (`512× H200` = `64`× 8-GPU nodes)** |
| **512-GPU `All-to-All` Bus Bandwidth (`busbw`)** | **`27.0 GB/s/GPU` (`54.0%` line-rate efficiency)** due to static ECMP elephant-flow hash collisions | `47.1 GB/s/GPU` (`94.2%` efficiency) | **`46.4 GB/s/GPU` (`92.8%` efficiency — `1.72×` faster than static ECMP and within `1.4 pts` of InfiniBand NDR!)** |
| **PFC Pause Storm & Deadlock Rate** | **`34.2%` of batches suffer cascading PFC pause stalls** | `0.0%` (credit-based link layer) | **`0.0%` (`ECN K_min=150KB` triggers `DCQCN` rate pacing well before `PFC X_off=480KB` + `200ms` PFC Watchdog)** |
| **Stranded GPU Compute Value** | **`21.8%` of GPU time wasted waiting on network (`112× H200 = $8.82M` stranded!)** | `<1.5%` | **`<2.2%` (recovers `112× H200 = $8.82M` of stranded compute vs. untuned RoCEv2!)** |
| **512-GPU Network Switch + Optics BOM** | `$3.45M` (wastes `$8.82M` of GPU cycles) | **`$6.46M`** (proprietary switch/optics premium) | **`$3.78M` (saves `$2.68M / -41.5%` in network BOM vs. InfiniBand NDR while keeping standard Ethernet/SONiC ops)** |

> **Architect's Takeaway**: Untuned Ethernet (`RoCEv2` with static 5-tuple `ECMP`) collapses to **`54.0%` bus-bandwidth efficiency (`27.0 GB/s` on a `50 GB/s` 400G link)** because high-rate RDMA Queue Pairs (elephant flows) hash-collide onto the same Spine uplinks, triggering cascading **`PFC` pause storms** that strand **`21.8%` of a `512× H200` cluster (`112× H200 = $8.82M` of wasted GPUs)**. By deploying **(1) an 8-Rail Optimized Topology with Adaptive Packet Spraying + NIC Out-of-Order (`OOO`) RDMA Placement**, **(2) "ECN-First, PFC-Last" Buffer Watermarks** ($K_{\min} = 150\text{ KB}, K_{\max} = 1,200\text{ KB}, P_{\max} = 10\%$ below $\text{PFC } X_{\text{off}} = 480\text{ KB}$ with `256 KB` in-flight headroom), and **(3) Priority Queue Isolation (`DSCP 26` for RDMA data, `DSCP 48` strict priority for `CNP` congestion notification packets)**, enterprises achieve **`92.8%` `busbw` efficiency (`46.4 GB/s`)**—matching `InfiniBand NDR` within `1.4%` while saving **`$2.68M (-41.5%)` in network BOM**.

---

## 2. Exact `algbw / busbw` & Lossless Buffer Watermark Formulas

1. **Converting `algbw` to Hardware `busbw`**:
   - **`AllReduce` (`TP / DP`)**: $\text{busbw} = \text{algbw} \times \frac{2(N-1)}{N}$
   - **`All-to-All` (`MoE EP` / Transpose)**: $\text{busbw} = \text{algbw} \times \frac{N-1}{N}$
   - At `400 Gbps` (`50.0 GB/s` unidirectional line rate), a healthy 512-GPU fabric must sustain **`busbw ≥ 45.0 GB/s` (`≥90%`)**.
2. **Buffer Watermark Sizing (`400GbE`, `RTT = 12 μs`, `BDP = 75 KB`)**:
   - **ECN Marking Threshold**: $K_{\min} = 2 \times \text{BDP} = \mathbf{150\text{ KB}}$, $K_{\max} = \mathbf{1,200\text{ KB}}$, $P_{\max} = \mathbf{10\%}$.
   - **PFC Lossless Headroom**: $X_{\text{hdrm}} \ge 2 \times B_{\text{port}} \times t_{\text{react}} + 2\times\text{MTU} \approx \mathbf{256\text{ KB}}$, `PFC X_off = 480 KB/port`, `PFC Watchdog = 200ms`.

---

## 3. Pre-Production Checklist

- [ ] Disable `PCIe ACS (Access Control Services)` in server BIOS so GPU-to-NIC `GPUDirect RDMA` P2P transfers never bounce through the CPU Root Complex.
- [ ] Map `RDMA` traffic to lossless `Priority 3 (DSCP 26)` and `DCQCN CNP` packets to strict-priority `Priority 6 (DSCP 48)`.
- [ ] Enable `Adaptive Routing / Dynamic Load Balancing (DLB)` on switches and `Out-of-Order (OOO) Direct Placement` on `ConnectX-7 / BlueField-3` NICs.
