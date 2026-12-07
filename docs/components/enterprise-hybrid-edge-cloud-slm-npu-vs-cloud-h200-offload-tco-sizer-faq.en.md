# Enterprise Hybrid Edge-Cloud AI Selection: 100% Cloud LLM vs. Client NPU/iGPU SLM Offload + Cloud H200 Sizer

> **Target Audience**: **Cloud & AI Solution Architects** designing enterprise workplace copilots across `50,000+` AI PCs, Macs, retail POS terminals, and field devices. This guide compares **sending `100%` of endpoint tasks (`1,000 QPS` aggregate) to central cloud `70B H200` servers (`620ms` TTFT, `64× H200` = `$4.61M`) vs. a Hybrid Edge-Cloud Architecture (`65%` routine/private tasks executed locally on client `45+ TOPS NPU / iGPU` via `ONNX Runtime GenAI / Windows ML / Llama.cpp / WebGPU` running `Phi-4-mini-3.8B / Qwen2.5-7B-INT4` at `85ms` local TTFT and `$0` cloud GPU cost, escalating only `35%` cross-corpus RAG/reasoning queries to `20× H200` in the cloud)**, accelerating weighted TTFT **`3.44×` (`620 → 180ms`)** and cutting 3-year cloud GPU TCO to **`$1.44M` (saving `$3.17M / -68.8%`)**.
> - **中文伴侣版本 (Chinese Companion)**: [企业级端云协同混合 AI 与万端智能办公选型指南](./enterprise-hybrid-edge-cloud-slm-npu-vs-cloud-h200-offload-tco-sizer-faq.md)
> - **Interactive H5 Learning Lab (`#498`)**: [hybrid-edge-cloud-slm-npu-vs-cloud-h200-offload-lab.html](../h5/hybrid-edge-cloud-slm-npu-vs-cloud-h200-offload-lab.html)
> - **Standalone HTML Sizer**: [enterprise-hybrid-edge-cloud-slm-npu-vs-cloud-h200-offload-tco-sizer.html](../reports/enterprise-hybrid-edge-cloud-slm-npu-vs-cloud-h200-offload-tco-sizer.html)
> - **7-Card 4:5 Visual Deck**: [enterprise-hybrid-edge-cloud-slm-npu-vs-cloud-h200-offload-tco-sizer-cards.html](../reports/enterprise-hybrid-edge-cloud-slm-npu-vs-cloud-h200-offload-tco-sizer-cards.html)

![Enterprise Hybrid Edge-Cloud AI Summary](../../assets/svg/enterprise-hybrid-edge-cloud-slm-npu-vs-cloud-h200-offload-tco-sizer-faq-summary.svg)

---

## 1. Executive Summary (`50,000` Enterprise Endpoints · `1,000 QPS` Aggregate Workplace AI Load)

| Metric | ⛔ Anti-Pattern: `100%` Cloud `70B H200` Serving | ☁️ Option A: Cloud-Only Small Model API | ✅ Option B (Recommended): `65% Client NPU/iGPU SLM (3.8B–7B INT4) + 35% Cloud 20×H200` | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Weighted Average `TTFT`** | `620.0 ms` (VPN + WAN + cloud queue) | `310.0 ms` | **`180.0 ms` (`85ms` zero-WAN local TTFT on `65%` of tasks)** | **`3.44×` faster response** |
| **09:00 Morning Inbox Surge Absorption** | ⛔ Floods central cloud GPU/PTU quotas | Requires burst quota | **✅ Absorbed locally by each employee's own laptop NPU (`0` cloud spike!)** | **Flattens login traffic storms** |
| **Local Draft & Screen Privacy** | ⛔ Uploaded over WAN | ⛔ Uploaded over WAN | **✅ Confidential local documents & screen context stay `100%` on-device** | **Zero WAN data exposure** |
| **Central Cloud Fleet & 3-Year TCO** | `64× H200` (**`$4.61M`**) | `$2.20M` | **`20× H200` (`$1.44M`, client NPU is `$0` sunk IT CapEx)** | **Saves `$3.17M` (`-68.8%`)** |

---

## 2. Production Landing Checklist

- [ ] **Harvest Sunk-Cost Client Silicon (`45+ TOPS NPU / iGPU`)**: Offload `65%` of single-file summarization, email drafting, grammar correction, and local UI intent routing to on-device `Phi-4-mini-3.8B / Qwen2.5-7B-INT4` (`~2.4–4.2 GB` footprint);
- [ ] **Standardize Cross-Platform Edge Runtimes**: Deploy `ONNX Runtime GenAI / Windows ML` on Windows AI PCs, `Llama.cpp Metal` on macOS, and `WebGPU` (`WebLLM`) for zero-install browser portals;
- [ ] **Privacy & Complexity Escalation Gate**: Keep sensitivity-labeled local files strictly on-device and escalate only `35%` enterprise-wide RAG and deep reasoning queries to the `20× H200` central cluster.
