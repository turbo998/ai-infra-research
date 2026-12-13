# Enterprise Cloud-Edge Hybrid AI Inference (**`NVIDIA Jetson Orin / IGX / L4` Edge vs. Cloud `H200` Hub**) Selection & Sizer (`#973`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-cloud-edge-hybrid-inference-l4-orin-973-faq.md`)](enterprise-cloud-edge-hybrid-inference-l4-orin-973-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#588`)**: **[Open 100-Site 85% Edge Closure + 15% Cloud Escalation Calculator, Orin vs. IGX vs. L4 Matrix & Offline Resilience H5 Lab](../h5/cloud-edge-hybrid-inference-l4-orin-973-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-cloud-edge-hybrid-inference-l4-orin-973-sizer.html](../reports/enterprise-cloud-edge-hybrid-inference-l4-orin-973-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-cloud-edge-hybrid-inference-l4-orin-973-cards.html](../reports/enterprise-cloud-edge-hybrid-inference-l4-orin-973-cards.html)**
> 🔗 **Related Deep Dives**: [Small-to-Large Cascade Routing (`#967`)](enterprise-cascade-routing-slm-distillation-flywheel-967-faq.en.md) · [5-Scenario SLA & Tail Latency (`#935`)](enterprise-five-scenario-sla-ttft-tpot-itl-goodput-935-faq.en.md)

![Enterprise Cloud-Edge Hybrid AI Selection Summary](../../assets/svg/enterprise-cloud-edge-hybrid-inference-l4_orin-973-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Streaming `100%` of Factory/Retail Camera & Audio Feeds to the Cloud Violates `<30 ms` SLAs and Costs `$4.03M`**:
   - Backhauling `1,000` streams across `100` sites consumes `12.0 Gbps` of WAN bandwidth (`$1.15M / 3 yr`), requires `40× H200 ($2.88M)` in the cloud, suffers `145 ms` WAN RTT, and halts production if external fiber is cut.
2. **`85%` Local Edge Closure (`18 ms` on `72W NVIDIA L4 / Jetson Orin`) + `15%` Cloud `8× H200` Escalation (Saving `-$2.56M / -63.5%`)**:
   - Running `TensorRT-LLM` `3B/7B FP8/INT4` models locally on **`72W NVIDIA L4 (24GB)` or `Jetson AGX Orin (64GB)`** resolves **`85%` of routine frames/queries on-site in `18 ms` with `100%` offline survival**, escalating only the **`15%` low-confidence anomaly crops** to a central **`8× H200`** hub (`12.0 → 1.4 Gbps` WAN `-88.3%`, cutting 3-year total TCO from `$4.03M` to **`$1.47M`, saving `-$2.56M / -63.5%`**).

| Edge Hardware Target | Power & Form Factor | Optimal Model Footprint | Best Enterprise Fit |
| :--- | :--- | :--- | :--- |
| **`NVIDIA L4` (`24 GB GDDR6`)** | **`72W` Low-Profile Single-Slot PCIe (No aux power)** | **`7B–14B FP8 / INT4` (`TensorRT-LLM`)** | **Retail stores & factory closets with existing 1U/2U x86 servers** |
| **`Jetson AGX Orin` (`64 GB` Unified)** | **`15–60W` Fanless / Ruggedized SoC** | **`1.5B–8B AWQ INT4`** | **Autonomous robots (AGV/AMR), vehicles, and harsh outdoor substations** |
| **`NVIDIA IGX Orin`** | Integrated `ISO 13849 / IEC 60601` Safety MCU + `100G` NIC | `7B–14B` + deterministic safety interlocks | Surgical robotics & functional-safety factory automation |
| **`NVIDIA L40S / RTX PRO 6000`** | `300–350W` Dual-Slot (Requires server-room cooling) | `32B–70B INT4 / FP8` | Regional branch hubs & hospital on-prem data rooms |

---

## ✅ 2. Pre-Production Checklist

- [ ] Cross-compile **`TensorRT-LLM` engines** in cloud CI/CD and push signed OTA bundles via **`Azure Arc / KubeEdge`**, and verify **24-hour WAN-disconnected survival** before production sign-off.
