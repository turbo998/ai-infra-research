# Enterprise Computer-Use / GUI Agent & Headless Browser Fleet Architecture & Sizing Guide: `Commercial Browser Cloud (Browserbase / Steel)` vs. `Full-Screen VLM Loop` vs. `82% Pruned A11y-Tree + 18% Set-of-Marks (SoM) VLM`

> **Language / 语言**: [简体中文](./enterprise-computer-use-gui-browser-agent-a11y-som-vlm-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/computer-use-gui-browser-agent-a11y-som-vlm-lab.html) · [🧮 HTML Interactive Sizer](../reports/enterprise-computer-use-gui-browser-agent-a11y-som-vlm-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-computer-use-gui-browser-agent-a11y-som-vlm-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_computer_use_gui_browser_agent_a11y_som_vlm_sizer/README.md)

![Enterprise Computer-Use & GUI Agent Architecture Summary](../../assets/svg/enterprise-computer-use-gui-browser-agent-a11y-som-vlm-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Read)

| Dimension | Option A: Commercial Browser Cloud (`Browserbase / Steel $0.10/session-hr`) + Cloud Computer-Use API | Option B: Homogeneous Full-Screen Screenshot VLM Loop (`64× H200` Guessing Raw `[x, y]` Pixels) | Option C (Recommended): **`82%` Pruned A11y-Tree Fast Path (`8×H200` `32B`) + `18%` `OmniParser` Set-of-Marks VLM (`4×L40S + 8×H200`) + 32-Node K8s Browser Pool** |
| :--- | :--- | :--- | :--- |
| **Target Scenario** | Low-volume public web scraping (`<50` concurrent sessions) without internal SSO | Pure remote-desktop research prototypes lacking DOM access | **Enterprise AI RPA replacement across SAP/ERP, tax/customs portals, and supply-chain web apps (`2,000` concurrent sessions · `150 steps/s` peak · `12` steps/task)** |
| **12-Step End-to-End Task Success Rate** | `84.5%` (raw pixel coordinate clicks drift `4–8px` on dense tables/dropdowns) | **`74.2%`** (direct `1920×1080` `[x,y]` coordinate regression compounds errors across 12 steps) | **`95.6%` (`+21.4 pts` via deterministic DOM `element_id` clicks on `82%` of steps + discrete `Set-of-Marks [1]..[N]` tag selection on `18%` visual steps)** |
| **Mean Step Latency & 12-Step E2EL** | `1,850 ms/step` (`22.2 s/task` due to cloud PNG upload RTT) | **`2,400 ms/step` (`28.8 s/task`)** (`3,600` visual tokens encoded on every step) | **`625 ms/step` (`7.5 s/task`, `3.84×` faster; A11y fast path takes only `320ms/step`)** |
| **Tokens Consumed per 12-Step Task** | `48,000` tokens/task | **`43,200` visual tokens/task** (`12 × 3,600` full-screen tile tokens) | **`10,440` tokens/task (`-75.8%` reduction; pruned A11y tree uses only `680` text tokens/step)** |
| **GPU Fleet & 3-Year Total TCO** | `0` self-hosted GPUs · **`$6.84M` 3-Yr SaaS + API Bill** (internal ERP cookies leave VPC) | **`64× H200` + `32` CPU browser nodes** · **`$5.62M` 3-Yr TCO** | **`4× L40S + 16× H200` (`-75.0%` H200s) + `32` CPU browser nodes · `$1.61M` 3-Yr TCO (`$5.23M / -76.5%` saved)** |

> **Architect's Takeaway**: Feeding a `1920×1080` full-screen screenshot (`3,600` visual tokens) into a `72B` VLM at every GUI action step requires **`64× H200`** at `150 steps/s` and achieves only **`74.2%` 12-step task completion** because raw `[x, y]` pixel regression frequently misses small ERP checkboxes. By adopting a **Dual-Path A11y-First + Set-of-Marks (SoM) Architecture**: **(1) `82%` of standard web steps** use Playwright CDP to extract a **Pruned Accessibility Tree (`680` text tokens/step)** routed to **`8× H200` (`Qwen2.5-32B-FP8`)** for deterministic `click_id(42)` execution in `320ms`; and **(2) `18%` of Canvas/Citrix/legacy steps** run **`OmniParser-v2` on `4× L40S` (`18ms`)** to overlay numbered `[1]..[N]` bounding-box tags before calling **`8× H200` (`Qwen2.5-VL-72B-FP8`)**, lifting 12-step task success to **`95.6%` (`+21.4 pts`)**, cutting `H200` GPUs by **`-75.0%` (`64 → 16× H200`)**, and saving **`$5.23M (-76.5%)` over 3 years**.

---

## 2. Quantitative Sizing Formulas (`2,000` Sessions · `150 Steps/s`)

1. **Fast Path (`82%` = `123 steps/s` on Pruned A11y Tree @ `680` Text Tokens/Step)**:
   At `19.5 steps/s/H200` on `Qwen2.5-32B-FP8` and $\rho = 0.80$ safety utilization:
   $$N_{\text{H200,A11y}} = \left\lceil \frac{123}{19.5 \times 0.80} \right\rceil = \mathbf{8\times\text{H200}}$$
2. **Visual Grounding Fallback (`18%` = `27 steps/s` on `OmniParser-v2 SoM + Qwen2.5-VL-72B-FP8`)**:
   - **`OmniParser-v2` Bounding-Box & Icon Tagger (`85 fps/L40S`)**: **`4× L40S`** (`18ms` latency).
   - **VLM SoM Selector (`4.3 steps/s/H200`)**: $\lceil 27 / (4.3 \times 0.80) \rceil = \mathbf{8\times\text{H200}}$.
3. **K8s Headless Browser Sandbox Pool (`2,000` Concurrent Sessions)**:
   At `380 MB` RAM and `0.25 vCPU` per isolated Chromium context, **`32` dual-socket CPU nodes (`64 vCPU / 256GB RAM` each, `$282K` 3-yr TCO)** host all `2,000` sessions inside the corporate intranet.

---

## 3. Pre-Production Checklist

- [ ] Strip non-interactive DOM wrappers (`<div>`/`<span>` without ARIA roles) via `Accessibility.getFullAXTree` to shrink `60K`-token raw HTML to `~680` tokens.
- [ ] Automatically fall back to the `4× L40S OmniParser SoM + 8× H200 VLM` visual path whenever an A11y click produces zero DOM mutation or XHR activity within `300ms`.
- [ ] Enforce **Human-in-the-Loop Action Gating** on irreversible financial/tax submission buttons (`Pay / Submit / Delete / Approve`).
