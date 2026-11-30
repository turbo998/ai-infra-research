# Enterprise 400G/800G AI RDMA Network Architecture & Capacity Sizer Guide (#683): Scale-Up (NVLink) vs. Scale-Out (InfiniBand NDR vs. RoCEv2), `algbw → busbw` Math, Dual-DSCP QoS Isolation & Layer-Wise KV Pipeline

> **Perspective**: Cloud & AI Solution Architect (written for Enterprise AI Network Architects, LLM Inference Platform Leads, and Capacity Planning Teams)  
> **Interactive H5 Learning Lab**: [`docs/h5/rdma-network-pd-kv-burst-alltoall-qos-sizer-lab.html`](../h5/rdma-network-pd-kv-burst-alltoall-qos-sizer-lab.html) · **Interactive Sizer**: [`docs/reports/enterprise-rdma-network-pd-kv-burst-alltoall-qos-busbw-sizer.html`](../reports/enterprise-rdma-network-pd-kv-burst-alltoall-qos-busbw-sizer.html) · **7-Card Benchmark Deck**: [`docs/reports/enterprise-rdma-network-pd-kv-burst-alltoall-qos-busbw-sizer-cards.html`](../reports/enterprise-rdma-network-pd-kv-burst-alltoall-qos-busbw-sizer-cards.html)

![Enterprise 400G/800G AI RDMA Network & PD KV Transfer Architecture](../../assets/svg/enterprise-rdma-network-pd-kv-burst-alltoall-qos-busbw-faq-summary.svg)

---

## ⚡ 3-Minute Executive Takeaways

1. **Why Does Standard `2:1` Oversubscribed RoCEv2 with Static 5-Tuple ECMP Collapse Under PD-Disaggregated + MoE Inference?**
   Production disaggregated LLM clusters carry two diametrically opposed traffic classes simultaneously: **① Prefill-to-Decode (`P→D`) KV Cache RDMA Write Elephant Flows** (`1,342.18 MB` per `16K` FP8 request, bursting `58.72–167.77 MB/NIC`) and **② Decode Cross-Node `Wide-EP All-to-All` / `TP` Mice Flows** (`128–520 KiB` per layer requiring `< 15 µs` completion). When both share a single default RoCEv2 priority queue (`TC3`) over static 5-tuple ECMP, hash collisions drive switch MMU buffer occupancy to **`18.45 MB`**, triggering **`1,420 PFC XOFF pauses/min`**. Head-of-Line (`HoL`) blocking inflates Decode `All-to-All` P99 latency from `14.6 µs` to **`410.0 µs/layer`**, pushing `P99 TPOT` to **`68.5 ms`** (`41.6%` SLA Goodput).
2. **Exact `algbw` (Algorithmic Bandwidth) to `busbw` (Physical Bus Bandwidth) Conversion Math**:
   - **Intra-Node NVLink 4/5 `NVLS / SHARP Tree AllReduce`**: In-switch reduction achieves $\text{busbw} = \text{algbw} \times 1.00$;
   - **Standard `Ring AllReduce`**: $\text{busbw} = \text{algbw} \times \frac{2(N-1)}{N}$ (`1.75×` at $N=8$);
   - **`Sequence Parallel AllGather / ReduceScatter`**: $\text{busbw} = \text{algbw} \times \frac{N-1}{N}$ (`0.875×` at $N=8$);
   - **`MoE Wide-EP All-to-All` (Dispatch / Combine)**: $\text{busbw} = \text{algbw} \times \frac{E-1}{E}$ (`0.9688×` at $E=32$);
   - **8-Rail Striped `P→D` KV Cache `GPUDirect RDMA Write`**: $\text{busbw} = \text{algbw} \times 1.00$.
3. **How `1:1` Rail-Optimized AI Ethernet RoCEv2 (`Spectrum-X / UEC Profile`) Matches `400G InfiniBand NDR` Latency at `-34.4%` Lower Annual TCO**:
   By combining **① 8-Rail `1:1` Non-Blocking Topology + Flowlet/Packet-Spraying Dynamic Load Balancing (`DLB`)** (`45.6 GB/s/NIC`, `91.2%` efficiency), **② Dual-DSCP Hardware Queue Isolation** (`DSCP 46 -> TC6 Strict Priority` for Decode `All-to-All` mice flows; `DSCP 26 -> TC3 DWRR + Early ECN Kmin=128KB/Kmax=1MB` for `P→D` KV elephant flows), and **③ `NIXL / Mooncake` Layer-Wise Asynchronous KV Pipelining** (hiding `88.5%` of KV transfer behind 80-layer Prefill compute so only **`4.09 ms`** tail latency is exposed), at `320 QPS` (`16K` context):
   - **`P99 TTFT` drops from `1,480 ms` to `235 ms` (`6.30×` faster)** — beating stop-and-copy `IB NDR` (`342 ms`) by **`31.3%`**;
   - **`P99 TPOT` drops from `68.5 ms` to `14.8 ms` (`4.63×` reduction)** with **`0` PFC storms**;
   - **Required fleet shrinks from `96× H200` (Scheme A) or `64× H200` (Scheme B) to `48× H200` (`16P + 32D`)**, cutting total annual GPU + Network TCO to **`$970,752/yr`** (saving **`$915,072/yr`** vs. Scheme A and **`$509,464/yr`** vs. InfiniBand NDR Scheme B).

---

## 🔍 6 Core Architectural Deep-Dive Questions & Hand Calculations

### Q1: Where Is the Exact Boundary Between Scale-Up (`NVLink / NVSwitch`) and Scale-Out (`InfiniBand / RoCEv2`)?

| Fabric Tier | Hardware Generation | Unidirectional BW / GPU | Latency Band | Target Parallelism Primitives | Architectural Guardrail |
|---|---|---|---|---|---|
| **Scale-Up (Intra-Node / Rack)** | `H200 NVLink 4` (8 GPUs)<br>`GB200 NVL72 NVLink 5` (72 GPUs) | **`450 GB/s`** (`900 GB/s` bidir)<br>**`900 GB/s`** (`1,800 GB/s` bidir) | **`0.6 – 1.5 µs`** | `TP=4/8` (2 AllReduces/layer)<br>Intra-rack `Wide-EP=32/64` | Never span `TP` outside the NVSwitch domain |
| **Scale-Out (Inter-Node RDMA)** | `400G IB NDR / RoCEv2` (8 NICs/node)<br>`800G IB XDR / UEC` (8 NICs/node) | **`50 GB/s / NIC`** (`400 GB/s`/node)<br>**`100 GB/s / NIC`** (`800 GB/s`/node) | **`2.0 – 12.0 µs`** | `P→D` KV Cache RDMA Write<br>Inter-node `PP`, `DP`, 2-tier `DeepEP` | Scale-Out is `9×–18×` narrower than NVLink |

---

### Q2: How Does the `GPUDirect RDMA` Zero-Copy Path Work, and Why Does Missing `PCIe ACS Off` Slash Bandwidth by `75%`?

1. **Zero-Copy P2P DMA Path (`HBM3e ↔ Local PCIe Gen5 Switch ↔ 400G RNIC ↔ Rail Leaf Switch`)**:
   - Each GPU and its paired `400G ConnectX-7 / BlueField-3` NIC sit under a dedicated local **PCIe Gen5 Switch**. With `nvidia-peermem` loaded and PCIe Access Control Services disabled (`ACS Off`), the RNIC reads/writes `PagedKV` blocks directly in GPU `HBM3e` via `BAR1` peer-to-peer DMA at **`45.6 – 47.5 GB/s/NIC`**.
2. **Broken Bounce-Buffer Fallback (`ACS On` or Cross-NUMA Root Complex)**:
   - If `PCIe ACS` remains enabled in BIOS/hypervisor, P2P transactions are forced up through the CPU Root Complex and Host DDR5 DRAM, collapsing effective throughput to **`10.5 – 12.8 GB/s`** (`-75%`).

---

### Q3: Exact `algbw → busbw` Collective Conversion Formulas & Latency Table

$$\text{algbw} = \frac{M}{T_{\text{comm}}}, \qquad \text{busbw} = \text{algbw} \times \kappa_{\text{primitive}} \implies T_{\text{comm}} = \alpha + \frac{M \cdot \kappa_{\text{primitive}}}{B_{\text{bus}}}$$

| Collective Primitive | Multiplier Formula $\kappa_{\text{primitive}}$ | Factor ($N=8 / E=32$) | Payload $M$ | Fabric & Sustained $B_{\text{bus}}$ | Latency $T_{\text{comm}}$ |
|---|---|---|---|---|---|
| **`TP AllReduce` (`NVLS / SHARP`)** | $\mathbf{1.00}$ | `1.0000×` | `32.0 MB` | `NVLink 4` (`762 GB/s`) | **`42.0 µs`** |
| **`TP AllReduce` (`Ring`)** | $\mathbf{\frac{2(N-1)}{N}}$ | `1.7500×` | `32.0 MB` | `NVLink 4` (`824 GB/s`) | **`68.0 µs`** |
| **`SP AllGather / ReduceScatter`** | $\mathbf{\frac{N-1}{N}}$ | `0.8750×` | `16.0 MB` | `400G RDMA` (`45.2 GB/s`) | **`310.0 µs`** |
| **`MoE Wide-EP All-to-All`** | $\mathbf{\frac{E-1}{E}}$ | `0.9688×` | `0.52 MB` / layer | `400G RDMA` (`34.5 GB/s`) | **`14.6 µs`** |
| **`PD KV Cache RDMA Write`** | $\mathbf{1.00}$ (8-Rail Striped) | `1.0000×` | `167.77 MB / NIC` | `400G RDMA` (`45.6 GB/s`) | **`3,680 µs` (`3.68 ms`)** |

---

### Q4: Dual-DSCP Queue Isolation (`TC6` Mice vs. `TC3` Elephant KV) + Early ECN / DCQCN Tuning

1. **`TC6` (`DSCP 46`) Strict Priority Queue (Mice Flows)**: Dedicated to `< 256 KiB` Decode `All-to-All` and `TP` collectives (`NCCL_IB_TC=184`). Switch hardware drains `TC6` ahead of all KV traffic, maintaining `< 48 KB` queue depth, **`0` PFC pauses**, and **`< 2.8 µs/hop`** switch residency.
2. **`TC3` (`DSCP 26`) DWRR (`70%`) + Early ECN (`K_min = 128 KB, K_max = 1,024 KB, P_max = 10%`)**: Dedicated to `P→D` KV Cache RDMA Write elephant bursts. Early ECN marking throttles RNIC senders smoothly via `DCQCN / ZTR-RTT` well before hitting the `192 KB` PFC headroom threshold.
3. **Hardware `PFC Watchdog` (`50 ms` drop-on-stall)**: Prevents any stuck NIC from propagating pause frames into the Spine.

---

### Q5: How Layer-Wise Asynchronous KV Pipelining (`NIXL / Mooncake`) Cuts Exposed KV Transfer from `35.6 ms` to `4.09 ms`

Instead of waiting for all 80 Prefill layers to finish before transmitting `1,342.18 MB` of FP8 KV cache (`Stop-and-Copy`, `35.62 ms` serial wait), **Layer-Wise Async Pipelining** dispatches each layer's `16.78 MB` (`2.10 MB/NIC`) RDMA Write immediately as Layer $l$ completes. **`88.5%`** of the wire transfer overlaps behind Prefill compute for Layers $2..80$, leaving only **`4.09 ms`** of exposed final-layer + queue tail latency!

---

### Q6: 3-Scheme Architecture Comparison Matrix (`320 QPS`, `16,384` Input Tokens, `512` Output Tokens)

| Dimension | Scheme A: `2:1` Oversubscribed RoCEv2<br>(Static ECMP + Shared Queue) | Scheme B: `1:1` Rail-Optimized `400G IB NDR`<br>(AR + VL0/1 + Stop-and-Copy KV) | Scheme C (`#683`): `1:1` Rail-Optimized `400G AI RoCEv2`<br>(`DLB + TC6/TC3 Dual-QoS + Layer-Wise KV`) |
|---|---|---|---|
| **Topology & Oversubscription** | `2:1` Leaf-Spine | `1:1` Rail-Optimized Fat-Tree | **`1:1` Rail-Optimized AI Ethernet (8 Rails)** |
| **Load Balancing** | Static 5-Tuple Hash ECMP | InfiniBand Adaptive Routing (`AR`) | **Flowlet / Packet-Spraying `DLB`** |
| **QoS & Congestion Control** | Shared `TC3` Queue (Frequent PFC) | Hardware `VL0` (Mice) / `VL1` (KV) | **`TC6` (SP Mice) + `TC3` (Early-ECN KV)** |
| **Effective BusBW / NIC** | `21.4 GB/s` (`42.8%`) | **`47.1 GB/s` (`94.2%`)** | **`45.6 GB/s` (`91.2%`, `2.13×` vs. A)** |
| **Peak Switch Queue / PFC** | `18,450 KB` / `1,420/min` ✕ | `420 KB` / `0/min` | **`380 KB` (`-97.94%`) / `0/min` ✓** |
| **Exposed P→D KV P99 Latency** | `59.80 ms` (Serial) | `35.62 ms` (Serial) | **`4.09 ms` (`88.5%` Overlapped, `-93.16%`)** |
| **Decode All-to-All P99 / Layer** | `410.0 µs / layer` | `13.8 µs / layer` | **`14.6 µs / layer` (`0.85 ms/step`)** |
| **System `P99 TTFT` / `P99 TPOT`** | `1,480 ms` / `68.5 ms` ✕ | `342 ms` / `16.4 ms` | **`235 ms` (`6.30×` faster) / `14.8 ms` (`4.63×` lower)** |
| **SLA Goodput** | `41.6%` | `96.8%` | **`99.5%` ✓** |
| **Fleet Size (`H200`)** | `96× H200` (`32P + 64D`, 12 Nodes) | `64× H200` (`24P + 40D`, 8 Nodes) | **`48× H200` (`16P + 32D`, 6 Nodes, `-50.0%` GPUs)** |
| **Total Annual GPU + Net TCO** | `$1,885,824 / yr` | `$1,480,216 / yr` | **`$970,752 / yr` (Saves `$915,072/yr` vs. A)** |
