# Enterprise AI Cluster Optical & Copper Interconnect (`400G/800G DAC` vs. `AEC` vs. `LPO` vs. `Pluggable DSP` vs. `CPO`) Selection, Link-Flap MTBF & 3-Year TCO Sizer Guide (#812)

> **Language / 语言**: [简体中文](./enterprise-ai-optical-interconnect-dac-aec-dsp-lpo-cpo-power-tco-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/ai-optical-interconnect-dac-aec-dsp-lpo-cpo-power-tco-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-ai-optical-interconnect-dac-aec-dsp-lpo-cpo-power-tco-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-ai-optical-interconnect-dac-aec-dsp-lpo-cpo-power-tco-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_ai_optical_interconnect_dac_aec_dsp_lpo_cpo_power_tco_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise AI Cluster Optical & Copper Interconnect DAC vs AEC vs LPO vs Pluggable DSP vs CPO Sizer Summary](../../assets/svg/enterprise-ai-optical-interconnect-dac-aec-dsp-lpo-cpo-power-tco-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | Option A: 100% Pluggable `DSP` Optical Transceivers (`17W` · `$1,100/module`) | Option B: All-Optical with `LPO` (`Linear Pluggable Optics` `8W` + Spine `DSP`) | Option C: In-Rack `DAC` + Cross-Rack `DSP` Optics | Option D: **Distance-Tiered Copper/Optical Hybrid (`45% DAC + 20% AEC + 10% LPO + 25% Spine DSP`)** ✅ |
|---|---|---|---|---|
| **Target Fabric (`1,024 GPUs` · `3,072` Ports)** | `128× 8-GPU` nodes across a `400G/800G` Rail-Optimized Leaf-Spine fabric (`3,072` transceiver endpoints) | Same (replaces `<30m` ToR/Leaf optics with DSP-less `8W` `LPO` modules) | Same (uses `DAC` inside racks and `DSP` optics across racks) | Same (pairs with `#802` Cold-Plate `DLC` compact racks: `≤3m` `0W DAC`, `3–7m` `5W AEC`, `7–30m` `8W LPO`, `>30m` `17W DSP`) |
| **Transceiver & Cable BOM (`3,072` Ends)** | **`$3.38M`** (`3,072 × $1,100`) | **`$2.49M`** (`LPO` saves `-28%`) | **`$2.06M`** | **`$1.04M` ✅ (Cuts interconnect BOM by `-69.1%`, saving `$2.34M`!)** |
| **Transceiver Power & 3-Yr Electricity** | **`52.2 kW`** (`$0.22M` w/ PUE) | **`31.9 kW`** (`$0.13M`) | `33.5 kW` (`$0.14M`) | **`16.5 kW` ✅ (`-68.4%` power · `$0.07M` 3-yr electricity)** |
| **Hop Latency & Annual Link Flaps** | `+120 ns` · **`42` optical flaps/yr** ❌ | **`+15 ns`** · `26` flaps/yr | `+65 ns` · `24` flaps/yr | **`<1–5 ns` on copper · Only `11` link flaps/yr ✅ (`-73.8%` fewer failures!)** |
| **3-Year Job-Restart Compute Waste** | **`$1.18M` lost compute** ❌ | `$0.73M` lost compute | `$0.68M` lost compute | **`$0.18M` lost compute ✅ (Reclaims `$1.00M` in uninterrupted GPU runs!)** |
| **3-Year Total Interconnect TCO** | **`$4.78M`** ❌ | **`$3.35M`** | **`$2.87M`** | **`$1.29M` ✅ (Saves `$3.49M / -73.0%` over 3 years!)** |

---

## 2. Core Architectural Deep Dive: `"Copper-First, LPO-Second, DSP-Last"` Distance Tiering

### Q1: Why do `17W` `DSP` optical transceivers cause `64%` of AI network link failures and how do `DAC`, `AEC`, and `LPO` fix them?
1. **`DAC` (`≤3m`, `0W`, `$120`) & `AEC` (`3–7m`, `5W`, `$380`)**: Eliminate laser diodes and optical lenses entirely (`8×–10×` higher MTBF than optics) at `1/9th` to `1/3rd` the cost of `$1,100` `DSP` transceivers.
2. **`LPO` (`Linear Pluggable Optics`, `7–30m`, `8W`, `$780`)**: Removes the `7nm` retiming `DSP` chip inside the optical module, cutting power by **`-50%`**, lowering module case temperature by `15°C` (`2.5×` longer laser life), and slashing serialization latency from `120ns` to **`15ns`**.
3. **Combined 4-Tier Savings (`45% DAC + 20% AEC + 10% LPO + 25% DSP`)**: Cuts `3,072`-port 3-year interconnect TCO from `$4.78M` to **`$1.29M` (`-$3.49M / -73.0%`)**.

---

## 3. Quantitative Decision Matrix (`1,024-GPU` Cluster · `3,072` High-Speed Endpoints)

| Metric | Option A: 100% `DSP` Optics | Option B: `LPO` + Spine `DSP` | Option C: In-Rack `DAC` + `DSP` | Option D: **4-Tier `DAC/AEC/LPO/DSP` Hybrid** ✅ |
|---|---|---|---|---|
| **Interconnect Hardware BOM** | `$3.38M` | `$2.49M` | `$2.06M` | **`$1.04M` ✅ (`-69.1%`)** |
| **Total Module Power & 3-Yr Elec** | `52.2 kW` (`$0.22M`) | `31.9 kW` (`$0.13M`) | `33.5 kW` (`$0.14M`) | **`16.5 kW` ✅ (`$0.07M` · `-68.4%`)** |
| **Annual Link Flaps & Restart Loss** | `42/yr` (`$1.18M` loss ❌) | `26/yr` (`$0.73M` loss) | `24/yr` (`$0.68M` loss) | **`11/yr` ✅ (`$0.18M` loss · `-73.8%` flaps)** |
| **3-Year All-In Interconnect TCO** | **`$4.78M`** ❌ | **`$3.35M`** | **`$2.87M`** | **`$1.29M` ✅ (Saves `$3.49M / -73.0%`)** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Enforce the `"Copper-First"` Distance Rule**: Mandate `0W DAC` for `≤3m`, `5W AEC` for `3–7m`, `8W LPO` for `7–30m`, and `DSP` optics only above `30m`.
- [ ] **2. Stream Switch `DOM` (`Rx Power`, `Case Temp > 68°C`, `FEC Slope`) into Auto-Cordon Alerts (`#799`)**: Replace degrading optics during maintenance windows before hard link flaps occur.
- [ ] **3. Inspect & Clean 100% of MPO Fiber End-Faces Before Day-0 Burn-In**: Eliminate dust-induced FEC bit errors.
