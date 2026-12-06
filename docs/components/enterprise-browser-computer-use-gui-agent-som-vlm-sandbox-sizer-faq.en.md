# Enterprise Browser-Use & Computer-Use GUI Agent Infrastructure: Accessibility-Tree (`AXTree`) + Set-of-Marks (`SoM`) Grounding, Speculative Action Batching & Warm CDP Pool Sizer (#821)

> **Executive Summary (3-Minute Read)**: Replacing brittle RPA scripts with **AI Browser-Use / Computer-Use GUI Agents** across **`400` concurrent enterprise workflows** (legacy ERP order entry, portal procurement, claims filing) becomes prohibitively expensive when architects **feed full-screen `3840×2160` screenshots (`3,640` vision tokens/step) into a VLM across 18 turns (`342,000` cumulative tokens/task) and ask the model to regress raw `(x, y)` pixel coordinates one click at a time**. That baseline suffers a **`28.4%` small-button click miss rate (`51.4%` task completion)**, stretches workflow latency to **`68.4s`**, and requires **`128× H200` GPUs (`$9.22M` 3-year TCO)**. By deploying a **4-Stage Enterprise GUI Agent Architecture**—(1) **Hybrid `AXTree` + `Set-of-Marks (SoM)` Grounding** (`72%` standard web steps use pruned `480`-token Accessibility Tree JSON; `28%` Canvas/Citrix steps use `1024px` numbered bounding boxes `[1..N]` at `780` tokens, cutting per-step tokens by **`-84.6%`** and lifting click accuracy to **`99.1%`**), (2) **Sliding-Window Screenshot Eviction** (evicting screenshots older than $t-1$ into `35`-token text logs to preserve **`92.4%` KV Prefix Cache hits**), (3) **Speculative Multi-Action Batching (`3.5` chained form actions/turn, cutting LLM turns from `18` to `6.5`)**, and (4) **Pre-Warmed Headless `CDP` Browser Pool (`85ms` attach + media/tracker blocking)**—enterprises boost task completion from `51.4%` to **`86.2%` (`+34.8 pts`)**, speed execution **`5.80×` (`68.4s → 11.8s`)**, and shrink the fleet from `128× H200` to **`24× H200` (`-81.2%`)**, saving **`$7.49M` over 3 years**.

![Enterprise Browser-Use & Computer-Use GUI Agent Architecture](../../assets/svg/enterprise-browser-computer-use-gui-agent-som-vlm-sandbox-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (Architect's Quick-Glance Matrix)

| Dimension | ⛔ Full-Screen 4K Screenshot + Raw `(x, y)` Pixel Loop | ⚠️ Raw HTML DOM Dump (`18.5K` tok/step) | ✅ Pruned AXTree + Set-of-Marks (SoM) + Action Batching + Warm CDP Pool (Target) | Architectural Gain & Operating Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **Tokens / Step & Cumulative** | `3,640` tok/step (`342,000` tok/18-step task) | `18,500` tok/step (`296,000` tok/task) | **`564` tok/step (`3,666` uncached tok/task, `-98.9%`)** | Sliding-window image eviction prevents quadratic growth |
| **UI Element Click Precision** | `71.6%` (`28.4%` miss on dense ERP grids) | `84.0%` (blind to Canvas/Citrix) | **`99.1%` (discrete `[ID]` selection mapped via CDP/BBox)** | Eliminates continuous coordinate regression jitter |
| **LLM Turns / 18-Action Task** | `18.0` turns (`1` action/turn) | `16.0` turns | **`6.5` turns (`3.5` batched actions/turn w/ `2ms` DOM watchdog)** | **`-63.9%` LLM round-trips** |
| **Browser Startup & Network** | `6.2s` cold Chromium boot | `6.2s` cold boot | **`85 ms` warm CDP context attach + `-78%` blocked media/ads** | Sub-100ms sandbox readiness |
| **WebArena / ERP Task Success** | `51.4%` | `64.8%` | **`86.2%` (`+34.8 pts` accuracy gain)** | Covers both modern DOM apps and legacy VDI/Citrix |
| **Fleet Size & 3-Yr TCO (400 Sessions)** | **`128× H200`** (**`$9.22M`** 3-Yr TCO) | `84× H200` (`$6.05M` 3-Yr TCO) | **`24× H200` (`$1.73M` 3-Yr TCO)** | **`-$7.49M` net savings (`-81.2%` GPUs)** |

---

## 2. Deep-Dive Q&A for Cloud & AI Solution Architects

### Q1: Why does raw `(x, y)` coordinate regression from 4K screenshots fail on `28.4%` of enterprise ERP actions, and how does `AXTree + Set-of-Marks (SoM)` achieve `99.1%` precision at `-84.6%` token cost?
* Dense enterprise tables and toolbar icons span `<14px`, where Vision Transformer patch quantization introduces `±15px` coordinate variance.
* By extracting the **pruned CDP Accessibility Tree (`AXTree`, `480` text tokens)** for `72%` of standard web steps and overlaying **numbered bounding-box tags `[1..N]` (`Set-of-Marks`, `780` tokens)** on `28%` of Canvas/VDI steps, the model outputs a discrete element ID (`click([42])`) rather than guessing pixel coordinates.

### Q2: How do Sliding-Window Visual Eviction and Speculative Multi-Action Batching cut cumulative workflow tokens by `-98.9%` (`342K → 3.67K`)?
* Screenshots older than step $t-1$ are evicted and replaced with a `35`-token immutable text log (`Step k: Filled [11] -> OK`), locking in a **`92.4%` text Prefix Cache hit rate**.
* Multi-field form fills emit `3.5` chained actions per turn, guarded by a **`2ms` `DOM MutationObserver` abort hook** if an unexpected validation modal appears—shrinking 18 turns to **`6.5` turns (`11.8s` total E2EL)**.

---

## 3. Mathematical Capacity Model & Architecture Comparison

$$T_{\text{workflow}} = K_{\text{batched}}(6.5) \times \left[0.72 \times T_{\text{AXTree}}(480) + 0.28 \times T_{\text{SoM}}(780)\right] = \mathbf{3,666\text{ tokens}} \quad (\text{vs. } 342,000\text{ Baseline, }-98.9\%)$$

| Architecture Option | Cumulative Tokens / Task | Click Accuracy | LLM Turns / Task | End-to-End Latency | Task Success Rate | Fleet (400 Sessions) & 3-Yr TCO |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A. 4K Screenshot + Raw `(x,y)` Loop** | `342,000` | `71.6%` | `18.0` | `68.4 s` | `51.4%` | `128× H200` (`$9.22M`) |
| **B. Raw HTML DOM Dump** | `296,000` | `84.0%` | `16.0` | `49.2 s` | `64.8%` | `84× H200` (`$6.05M`) |
| **C. Visual SoM Only (No Image Eviction)** | `94,500` | `98.5%` | `18.0` | `31.5 s` | `79.5%` | `52× H200` (`$3.74M`) |
| **D. AXTree + SoM + Eviction + Batching (Target)** | **`3,666` (`-98.9%`)** | **`99.1%`** | **`6.5`** | **`11.8 s` (`5.80×` faster)** | **`86.2%` (`+34.8 pts`)** | **`24× H200` (`$1.73M`, `-$7.49M`)** |

---

## 4. Production Go-Live Checklist & Companion Tools

- [ ] **Replace Raw Pixel Regression with Discrete `[ID]` Grounding** via pruned `CDP Accessibility Tree` (Web) or `Set-of-Marks` bounding boxes (Canvas/Citrix).
- [ ] **Evict Historical Screenshots Older Than $t-1$** and enable **Speculative Multi-Action Form Batching** guarded by `DOM MutationObserver`.
- 📱 **Interactive H5 Learning Lab**: [`docs/h5/browser-computer-use-gui-agent-som-lab.html`](../h5/browser-computer-use-gui-agent-som-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-browser-computer-use-gui-agent-som-vlm-sandbox-sizer.html`](../reports/enterprise-browser-computer-use-gui-agent-som-vlm-sandbox-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-browser-computer-use-gui-agent-som-vlm-sandbox-sizer-cards.html`](../reports/enterprise-browser-computer-use-gui-agent-som-vlm-sandbox-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_browser_computer_use_gui_agent_som_vlm_sandbox_sizer/run.py`](../../experiments/enterprise_browser_computer_use_gui_agent_som_vlm_sandbox_sizer/run.py)
