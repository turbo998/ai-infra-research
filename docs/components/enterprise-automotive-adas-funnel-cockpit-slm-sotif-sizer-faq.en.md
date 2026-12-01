# Enterprise Automotive `0.4%` Shadow-Mode Corner-Case Funnel, In-Cabin `<185ms` Cockpit SLM & `ISO 21448 (SOTIF)` Selection (`Tier-1 Cloud Cockpit` vs `Cloud Mobility Suite` vs `In-Vehicle Orin/Thor 7B-INT4 + 0.4% Edge Funnel + 32×H200 4D Auto-Labeling`)

> **Navigation**: [中文版](./enterprise-automotive-adas-funnel-cockpit-slm-sotif-sizer-faq.md) · [Interactive H5 Lab](../h5/automotive-adas-funnel-cockpit-slm-sotif-sizer-lab.html) · [HTML Interactive Sizer](../reports/enterprise-automotive-adas-funnel-cockpit-slm-sotif-sizer.html) · [7-Card 4:5 Benchmark Deck](../reports/enterprise-automotive-adas-funnel-cockpit-slm-sotif-sizer-cards.html) · [Reproducible Model](../../experiments/enterprise_automotive_adas_funnel_cockpit_slm_sotif_sizer/run.py)

![Enterprise Automotive ADAS Data Funnel & Cockpit SLM Summary](../../assets/svg/enterprise-automotive-adas-funnel-cockpit-slm-sotif-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (3-Minute Read)

| Dimension | Commercial Tier-1 Cloud Cockpit + `5%` Upload | Cloud Hyperscaler Mobility Suite | **Edge-Cloud Automotive (`In-Cabin Orin/Thor 7B-INT4` + `0.4%` Shadow Funnel + `32×H200` 4D Factory)** |
| :--- | :--- | :--- | :--- |
| **3-Year TCO (`500,000` Vehicles · `150 PB/Mo` Raw)** | `$14.40M` | `$9.84M` | **`$1.96M` (Saves `$12.44M` / `-86.4%`)** |
| **In-Cabin Vehicle-Control Voice `P99` Latency** | `680.0 ms` (Cellular RTT) | `490.0 ms` | **`185.0 ms` (On-chip `W4A16 + EAGLE` speculative)** |
| **Underground Garage / Tunnel Offline Availability** | `0.0%` (Fails offline) | `0.0%` | **`100.0%` (Local `xgrammar` CAN/SOA function call)** |
| **Uploaded Sensor Data Share (`150 PB/Mo` Raw)** | `5.0%` (`7.5 PB/mo`) | `2.5%` (`3.75 PB/mo`) | **`0.4%` (`0.60 PB/mo`, `-99.6%` bandwidth/storage)** |
| **4D Multi-Sensor Occupancy Labeling Cost / Clip** | `$0.450 / clip` | `$0.280 / clip` | **`$0.012 / clip` (`32× H200` offline teacher factory)** |

**Architect's Verdict**:
Never stream raw fleet video over cellular links or route latency-critical in-cabin vehicle controls (`HVAC`, windows, ADAS settings) through cloud APIs (`680 ms` lag and `0%` tunnel availability). Deploy an **Edge-Cloud Automotive Architecture**:
1. **In-Vehicle Cockpit (`NVIDIA Drive Orin / Thor`)**: Runs a `7B-INT4 + EAGLE` SLM locally in **`185 ms P99`** (`100%` offline tunnel availability) gated by deterministic `ASIL-B` vehicle-speed interlocks;
2. **Shadow-Mode Corner-Case Funnel (`0.4%` Upload, `-99.6%` Volume)**: Uploads `15s` clips over Wi-Fi only on driver disengagements, trajectory divergence, or `SigLIP` rare-object embeddings (`150 PB → 0.60 PB/mo`);
3. **Cloud 4D Auto-Labeling Factory (`32× H200`)**: Offline multi-camera/LiDAR teacher distillation labels 4D occupancy at **`$0.012/clip`**, saving **`$12.44M` (`-86.4%`)** over 3 years.

---

## 2. Production Landing Checklist
- [ ] Gate all in-cabin AI vehicle-control function calls behind a deterministic `CAN/SOA` speed-and-gear safety state machine.
- [ ] Anonymize license plates and pedestrian faces at the edge before cloud ingestion.
