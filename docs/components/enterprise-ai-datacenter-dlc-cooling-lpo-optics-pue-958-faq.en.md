# Enterprise High-Density AI Datacenter Liquid Cooling (**`Air` vs. `RDHx` vs. `Cold-Plate DLC`**) & 400G/800G Interconnect (**`DAC/ACC` vs. `LPO` vs. `DSP`**) TCO Sizer (`#958`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-ai-datacenter-dlc-cooling-lpo-optics-pue-958-faq.md`)](enterprise-ai-datacenter-dlc-cooling-lpo-optics-pue-958-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#573`)**: **[Open Rack Power & PUE 1.42→1.12 Calculator, Cold-Plate DLC Zero-Throttling & DAC/LPO/DSP Matrix H5 Lab](../h5/ai-datacenter-dlc-cooling-lpo-optics-pue-958-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-ai-datacenter-dlc-cooling-lpo-optics-pue-958-sizer.html](../reports/enterprise-ai-datacenter-dlc-cooling-lpo-optics-pue-958-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-ai-datacenter-dlc-cooling-lpo-optics-pue-958-cards.html](../reports/enterprise-ai-datacenter-dlc-cooling-lpo-optics-pue-958-cards.html)**
> 🔗 **Related Deep Dives**: [Scale-Up vs. Scale-Out AI Fabrics (`#933`)](enterprise-ai-network-scaleup-scaleout-rocev2-busbw-933-faq.en.md) · [Cloud Flagship GPU SKUs (`#948`)](enterprise-azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-faq.en.md)

![Enterprise AI Datacenter Liquid Cooling & LPO Optics Summary](../../assets/svg/enterprise-ai-datacenter-dlc-cooling-lpo-optics-pue-958-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Air Cooling Above `45 kW/Rack` Wastes `12.5%` of GPU Compute (`64× H200 = $3.64M`)**:
   - In legacy air-cooled halls (`PUE = 1.42`), H200/B200 junction temperatures above `82°C` trigger **`12.5%–18.5%` thermal clock throttling**, while `16W` `800G DSP` optical transceivers above `70°C` suffer `3.4×` higher link-flap rates during collective `AllReduce / All-to-All`.
2. **Direct-to-Chip Cold-Plate DLC (`PUE = 1.12`) + Tiered `DAC/ACC (≤3m) + LPO (≤100m)` Interconnects (Saving `-$4.82M`)**:
   - Concentrating nodes into **`80–132 kW` Cold-Plate DLC racks** eliminates thermal throttling (`448× H200` matches the effective output of `512` throttled air-cooled GPUs, saving **`-$3.64M`**) and shortens cable runs so in-rack links use **`0.1W` `DAC/ACC` copper** and Leaf-Spine links (`≤50m`) use **`8.5W` `LPO` linear optics** (`-48%` optical power, `-65%` link flaps, and `-$1.18M` facility/optics savings).

| Tier / Medium | Density / Reach Boundary | Power / Efficiency | Best Enterprise Fit |
| :--- | :--- | :--- | :--- |
| **Direct-to-Chip Cold-Plate `DLC` (`CDU N+1`)** | **`50–140 kW/rack`** | **`PUE 1.10–1.14` (`0%` throttling)** | **Mandatory standard for dense `H200 / B200 / GB200 NVL72`** |
| **Passive/Active Copper (`DAC / ACC`)** | **`≤ 3m–5m` (In-Rack ToR)** | **`0.1W` · `1/8` cost of optics** | **100% of intra-rack GPU-to-Leaf links (zero laser flaps)** |
| **Linear Pluggable Optics (`800G LPO`)** | **`5m–100m` (Leaf-to-Spine)** | **`8.5W` (`-48%` power, `-120ns`)** | **Same-hall Leaf-Spine fabrics (`-65%` thermal flap rate)** |
| **Full `DSP` Optical Transceiver (`800G DR8/FR4`)** | `100m–2km` (Cross-Hall) | `16W` | Long-reach Spine-to-Core or cross-hall runs only |

---

## ✅ 2. Pre-Production Checklist

- [ ] Mandate **Direct-to-Chip Cold-Plate DLC** whenever rack power exceeds **`45 kW/rack`**, and use high rack density to replace short-reach DSP optics with **in-rack `DAC` copper (`≤3m`) and Leaf-Spine `LPO` (`≤50m`)**.
