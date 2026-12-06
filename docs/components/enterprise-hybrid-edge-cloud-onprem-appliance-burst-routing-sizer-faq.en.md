# Enterprise Hybrid Edge-Cloud AI Architecture: On-Premises Factory/Hospital/Branch Appliances (`L40S / RTX PRO`) & Cloud Burst Split-Routing Sizer (#828)

> **Executive Summary (3-Minute Read)**: Deploying real-time multimodal and LLM workloads across **`50` distributed enterprise sites (manufacturing plants, hospital campuses, retail hubs; `800` aggregate QPS)** hits severe bottlenecks under both **100% Cloud-Centralized Backhaul**—which requires **`12.0 Gbps` of dedicated MPLS/SD-WAN links (`$2.16M`) + `88× H200` cloud GPUs (`$6.34M`, totaling `$8.50M` 3-year TCO)**, suffers **`185ms` WAN RTT** (breaking `<25ms` line-side inspection SLAs), and has **`0%` offline survivability** during ISP fiber cuts—and **100% Isolated On-Premises Peak Provisioning (`$11.20M` 3-year TCO with `72%` idle hardware waste)**. By architecting a **`78/22` Hybrid Edge-Cloud Split-Routing Topology**—(1) a **Compact `2U` Air-Cooled PCIe Edge Appliance (`2× L40S / RTX PRO 6000`) per site** serving **`78%` of latency-critical (`14.5ms` P99) and privacy-pinned traffic locally** on distilled `14B FP8` + Vision/ASR models, (2) **Edge Confidence & Burst Split-Routing** forwarding only **`22%` compressed text/metadata escalations (`-86.0%` WAN bandwidth: `12.0 → 1.68 Gbps`)** to a shared **`20× H200` Central Cloud Pool (`671B` Frontier)**, and (3) **Disconnected Autonomy (`99.995%` site survivability during WAN outages) + GitOps OTA LoRA updates**—enterprises cut cloud H200 GPUs by **`-77.3%` (`88 → 20× H200`)** and reduce total 3-year TCO from `$8.50M` to **`$4.32M` (saving `-$4.18M` vs. Cloud-Only and `-$6.88M` vs. Pure On-Prem)**.

![Enterprise Hybrid Edge-Cloud Split-Routing & On-Prem Appliance Architecture](../../assets/svg/enterprise-hybrid-edge-cloud-onprem-appliance-burst-routing-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (Architect's Quick-Glance Matrix)

| Dimension | ⛔ 100% Cloud-Centralized + Raw WAN Backhaul | ⚠️ 100% Isolated On-Prem Peak Provisioning | ✅ 78/22 Hybrid Edge-Cloud: 2U Edge Appliance + 20× Cloud H200 (Target) | Architectural Gain & Operating Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **Line-Side P99 Latency** | `185.0 ms` (fails `<25ms` PLC/clinical SLA) | `14.5 ms` | **`14.5 ms` on 78% local path (`12.8×` faster than WAN)** | Real-time defect ejection & clinical voice |
| **WAN Uplink Bandwidth** | `12.0 Gbps` (`$2.16M` 3-yr MPLS lease) | `0.2 Gbps` | **`1.68 Gbps` (`-86.0%` bandwidth; raw video/PHI stays on-prem)** | Saves **`$1.86M`** in 3-year telecom circuit fees |
| **Offline WAN-Cut Survivability** | `0.0%` (site halts on ISP cut) | `99.995%` | **`99.995%` (local `14B` autonomously absorbs 100% critical ops)** | Zero factory/hospital stoppages during fiber cuts |
| **Cloud H200 Fleet Size** | **`88× H200`** (`$6.34M` GPU TCO) | `0` (`150+` oversized edge servers) | **`20× H200` (`$1.44M` Cloud GPU TCO, `-77.3%` cloud GPUs)** | Central cloud pool multiplexes 50-site bursts |
| **Total 3-Year TCO (Cloud+Edge+WAN)** | **`$8.50M`** | **`$11.20M`** (`72%` idle capacity) | **`$4.32M` (`$1.44M` Cloud + `$2.58M` Edge + `$0.30M` WAN)** | **`-$4.18M` saved vs Cloud (`-$6.88M` vs Pure Edge)** |

---

## 2. Deep-Dive Q&A for Cloud & AI Solution Architects

### Q1: How does the `78/22` Edge-Cloud Split Router cut both WAN bandwidth by `-86.0%` and central Cloud GPUs by `-77.3%`?
* Raw high-frame-rate factory camera streams and inpatient clinical audio never traverse the WAN: the on-site `2U` appliance (`2× L40S`) filters frames, strips PHI, and resolves **`78%` of routine queries locally in `14.5ms`** using the weekly-distilled `14B FP8` specialist (`#818`).
* Only **`22%` of low-confidence multi-hop reasoning tasks and burst overflows** are transmitted as compressed JSON/text (`1.68 Gbps`) to the shared **`20× H200` Cloud `671B` Pool**, statistical-multiplexing peak variance across all 50 sites.

---

## 3. Mathematical Capacity Model & Architecture Comparison

$$\text{TCO}_{\text{Hybrid, 3Yr}} = \underbrace{\$1.44\text{M}}_{20\times\text{Cloud H200}} + \underbrace{\$2.58\text{M}}_{50\times\text{2U Edge Appliances}} + \underbrace{\$0.30\text{M}}_{1.68\text{ Gbps WAN}} = \mathbf{\$4.32\text{M}} \quad (\text{vs. } \$8.50\text{M Cloud-Only, }-\$4.18\text{M})$$

| Architecture Option | Local P99 Latency | WAN Bandwidth | Offline Survivability | Cloud H200 GPUs | Total 3-Year TCO (All-In) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A. 100% Cloud-Centralized + WAN** | `185.0 ms` | `12.0 Gbps` | `0.0%` | `88× H200` | `$8.50M` |
| **B. 100% Isolated On-Prem Peak Silos** | `14.5 ms` | `0.2 Gbps` | `99.995%` | `0` (`150` edge nodes) | `$11.20M` |
| **C. Edge CV Only + 100% Cloud LLM** | `140.0 ms` | `4.5 Gbps` | `35.0%` | `68× H200` | `$6.85M` |
| **D. 78/22 Hybrid Edge-Cloud Split (Target)** | **`14.5 ms` (`12.8×`)** | **`1.68 Gbps` (`-86.0%`)** | **`99.995%`** | **`20× H200` (`-77.3%`)** | **`$4.32M` (`-$4.18M` saved)** |

---

## 4. Production Go-Live Checklist & Companion Tools

- [ ] **Standardize Branch/Factory Closets on `300–350W PCIe` Air-Cooled `2U` Appliances** (`L40S / RTX PRO 6000`) managed via declarative `K3s / Azure Arc` GitOps.
- [ ] **Test Automatic `10ms` Offline Fallback** so local `14B` models absorb `100%` of critical site operations whenever WAN RTT exceeds `400ms`.
- 📱 **Interactive H5 Learning Lab**: [`docs/h5/hybrid-edge-cloud-appliance-burst-routing-lab.html`](../h5/hybrid-edge-cloud-appliance-burst-routing-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-hybrid-edge-cloud-onprem-appliance-burst-routing-sizer.html`](../reports/enterprise-hybrid-edge-cloud-onprem-appliance-burst-routing-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-hybrid-edge-cloud-onprem-appliance-burst-routing-sizer-cards.html`](../reports/enterprise-hybrid-edge-cloud-onprem-appliance-burst-routing-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_hybrid_edge_cloud_onprem_appliance_burst_routing_sizer/run.py`](../../experiments/enterprise_hybrid_edge_cloud_onprem_appliance_burst_routing_sizer/run.py)
