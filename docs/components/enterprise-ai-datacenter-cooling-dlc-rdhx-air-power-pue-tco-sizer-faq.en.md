# Enterprise High-Density AI Datacenter Cooling & Power Sizer Guide: `Air Cooling (≤35kW)` vs. `Rear-Door RDHx (55kW)` vs. `Direct-to-Chip Cold-Plate DLC (130kW+)` PUE, Thermal Throttling & Optical BOM TCO (#802)

> **Language / 语言**: [简体中文](./enterprise-ai-datacenter-cooling-dlc-rdhx-air-power-pue-tco-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/ai-datacenter-cooling-dlc-rdhx-air-power-pue-tco-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-ai-datacenter-cooling-dlc-rdhx-air-power-pue-tco-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-ai-datacenter-cooling-dlc-rdhx-air-power-pue-tco-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_ai_datacenter_cooling_dlc_rdhx_air_power_pue_tco_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise AI Datacenter Cooling Air vs RDHx vs Cold-Plate DLC PUE & TCO Sizer Summary](../../assets/svg/enterprise-ai-datacenter-cooling-dlc-rdhx-air-power-pue-tco-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | Option A: De-Rated Air Cooling (`20kW/rack` · 33 Racks, 2 Nodes/Rack) | Option B: Forced Dense Air Cooling (`41kW/rack` · 16 Racks, 4 Nodes/Rack) | Option C: Chilled-Water Rear-Door Heat Exchanger (`RDHx @ 50kW/rack` · 13 Racks) | Option D: **Direct-to-Chip Cold-Plate Liquid Cooling (`DLC + CDU @ 82–135kW/rack` · 8 Racks)** ✅ |
|---|---|---|---|---|
| **Target Cluster (`512× H200` · `652.8 kW` IT)** | `64× 8-GPU` nodes (`10.2 kW/node`) spread thinly across `33` racks to respect air-cooling limits | Same (`4` nodes/rack pushes air cooling past thermal recirculation limits) | Same (`5` nodes/rack; rear-door coil removes `85%` of exhaust heat without server plumbing changes) | Same (`8` nodes/rack = `81.6 kW/rack`, or `132 kW/rack` for `GB200 NVL72`; cold plates capture `82%` of heat into `40°C` water) |
| **Rack Count & Long-Reach Optical Penalty** | **`33` racks** (`30–50m` cable runs add **`+$0.68M`** in long-reach optical transceivers) | `16` racks (`+$0.24M` optical penalty) | **`13` racks** (`+$0.16M` optical penalty) | **`8` contiguous racks ✅ (`$0` optical penalty; enables short-reach DAC/AOC cables)** |
| **Facility `PUE` & 3-Yr Electricity (`$0.12/kWh`)** | **`PUE = 1.52`** (`$3.13M` 3-yr power) | **`PUE = 1.48`** (`$3.05M` 3-yr power) | **`PUE = 1.26`** (`$2.60M` 3-yr power) | **`PUE = 1.12` ✅ (`-76.9%` cooling overhead · `$2.31M` 3-yr power, saving `$0.82M`)** |
| **GPU Die Temp & Thermal Throttling Loss** | `76°C` / **`4.5%` summer throttle (`-$1.81M` lost GPU value)** | **`84°C+` ❌ / `14.2%` thermal throttle (`-$5.73M` lost GPU value!)** | `71°C` / **`0.8%` minor throttle (`-$0.32M`)** | **`56°C` ✅ / `0.0%` thermal throttling (`$0` compute loss)** |
| **Cooling / Manifold Retrofit CapEx** | `$0.18M` | `$0.22M` | `$0.48M` | **`$0.62M` (8 rack manifolds + N+1 row CDUs)** |
| **3-Year Full Facility + Optical + Throttle TCO** | **`$5.81M`** | **`$9.23M`** ❌ | **`$3.56M`** | **`$2.93M` ✅ (Saves `$2.88M / -49.6%` vs. De-Rated Air, `-$6.31M` vs. Forced Air)** |

---

## 2. Core Architectural Deep Dive: Why Air Cooling Fails Above `40 kW/Rack` & How `DLC` Saves `$2.88M–$6.31M`

### Q1: Why does forcing `4` `8× H200` nodes (`40.8 kW`) into an air-cooled rack destroy `$5.73M` in GPU compute?
Water carries **`3,500×` more heat per unit volume** than air. Above `35–40 kW/rack`, hot exhaust air recirculates into top-of-rack server intakes, pushing GPU die temperatures past the **`83°C` `SW Thermal Slowdown` threshold** (`-14.2%` cluster MFU loss = **`$5.73M` wasted GPU compute** on a `$40.32M` `512× H200` fleet). Conversely, spreading those `64` servers across `33` half-empty racks (`20 kW/rack`) inflates `PUE` to `1.52` (`+$0.82M` electricity) and forces `30–50m` optical cabling (`+$0.68M` BOM).

### Q2: When should architects choose `RDHx` (`50–60 kW/rack`) vs. Direct-to-Chip Cold-Plate `DLC` (`80–140 kW/rack`)?
- **Chilled-Water `RDHx` (`PUE = 1.26`, `$3.56M` 3-yr TCO)**: Best for retrofitting existing air-cooled colocation halls (`40–60 kW/rack`) where server cold-plate plumbing is unavailable.
- **Direct-to-Chip Cold-Plate `DLC` (`PUE = 1.12`, `$2.93M` 3-yr TCO)**: Mandatory for `B200 / GB200 NVL72` (`132 kW/rack`) and optimal for `≥64-node` `H200` clusters — compacting `64` nodes into **`8` racks**, eliminating `$0.68M` in long-reach optics, and keeping GPU dies at **`56°C` (`0.0%` thermal throttling)**.

---

## 3. Quantitative Decision Matrix (`512× H200` · `652.8 kW` IT Load · 3-Year Total Facility & Throttle Ledger)

| Metric | Option A: De-Rated Air (`20kW/rack`) | Option B: Forced Air (`41kW/rack`) | Option C: Rear-Door `RDHx` (`50kW/rack`) | Option D: **Cold-Plate `DLC` (`82kW/rack`)** ✅ |
|---|---|---|---|---|
| **Rack Count & Optical BOM Penalty** | `33` racks (`+$0.68M` optics) | `16` racks (`+$0.24M` optics) | `13` racks (`+$0.16M` optics) | **`8` racks ✅ (`$0` optical penalty)** |
| **Facility `PUE` & 3-Yr Electricity** | `1.52` (`$3.13M`) | `1.48` (`$3.05M`) | `1.26` (`$2.60M`) | **`1.12` ✅ (`$2.31M` · `-76.9%` cooling power)** |
| **GPU Die Temp & 3-Yr Throttle Loss** | `76°C` (`4.5%` = `$1.81M` loss) | `84°C+` (`14.2%` = `$5.73M` loss ❌) | `71°C` (`0.8%` = `$0.32M` loss) | **`56°C` ✅ (`0.0%` = `$0` loss)** |
| **Cooling Infrastructure CapEx** | `$0.18M` | `$0.22M` | `$0.48M` | **`$0.62M`** |
| **3-Year Total Cost (Power+Optics+Throttle+CapEx)** | **`$5.81M`** | **`$9.23M`** ❌ | **`$3.56M`** | **`$2.93M` ✅ (Saves `$2.88M / -49.6%`)** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Mandate Cold-Plate `DLC` Above `55–60 kW/Rack` (and for All `B200 / GB200 NVL72` Racks)**: Use `RDHx` (`40–55 kW/rack`) only for legacy colocation halls without liquid manifolds.
- [ ] **2. Design Secondary Coolant Loops for `35°C–40°C` Warm-Water Free Cooling**: Eliminate chiller compressor power for `85%+` of the year (`PUE ≤ 1.12`).
- [ ] **3. Specify Dripless Blind-Mate QDCs, `N+1` Row CDUs, and `500ms` Leak Shutoff Valves**: Ensure zero-downtime server servicing.
