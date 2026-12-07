# Enterprise Document Intelligence (IDP) & VLM OCR Selection: Azure AI Document Intelligence / Mistral OCR vs. 2-Stage L40S + H200 Dynamic-Tile VLM Sizer

> **Target Audience**: **Cloud & AI Solution Architects** designing financial statement parsers, insurance claims processors, and multimodal RAG ingestion pipelines. This guide compares **managed cloud IDP APIs (`Azure AI Document Intelligence`, `Mistral OCR`) vs. monolithic full-page `72B VLM` pipelines vs. a self-hosted 2-Stage Hybrid IDP architecture (`8×L40S DocLayout-YOLO + PaddleOCR/GOT-OCR2` fast lane + `16×H200 Qwen2.5-VL-72B-FP8` cropped ROI VLM)**, proving why feeding `2.5M` full-page scans/day (`4,096` visual tokens/page) into a `72B VLM` burns `80× H200` GPUs (`$5.76M`), and how **2-stage layout routing (`70%` pages solved on `8× L40S` in `35ms`, `30%` complex regions cropped to `1,280` tokens on `16× H200`)** lifts Table TEDS accuracy to **`96.8%`**, cuts `P99` page latency from `3,400ms` to **`420ms`**, and reduces 3-year GPU TCO to **`$1.35M` (saving `$4.41M / -76.6%`)**.
> - **中文伴侣版本 (Chinese Companion)**: [企业级智能文档理解（IDP / VLM OCR）与财报票据提取平台选型指南](./enterprise-document-intelligence-vlm-ocr-azure-di-vs-qwen-vl-dynamic-tile-sizer-faq.md)
> - **Interactive H5 Learning Lab (`#476`)**: [document-intelligence-vlm-ocr-azure-di-vs-qwen-vl-sizer-lab.html](../h5/document-intelligence-vlm-ocr-azure-di-vs-qwen-vl-sizer-lab.html)
> - **Standalone HTML Sizer**: [enterprise-document-intelligence-vlm-ocr-azure-di-vs-qwen-vl-dynamic-tile-sizer.html](../reports/enterprise-document-intelligence-vlm-ocr-azure-di-vs-qwen-vl-dynamic-tile-sizer.html)
> - **7-Card 4:5 Visual Deck**: [enterprise-document-intelligence-vlm-ocr-azure-di-vs-qwen-vl-dynamic-tile-sizer-cards.html](../reports/enterprise-document-intelligence-vlm-ocr-azure-di-vs-qwen-vl-dynamic-tile-sizer-cards.html)

![Enterprise Document Intelligence VLM OCR Sizer Summary](../../assets/svg/enterprise-document-intelligence-vlm-ocr-azure-di-vs-qwen-vl-dynamic-tile-sizer-faq-summary.svg)

---

## 1. Executive Summary (`2.5M` Pages/Day · `120 Pages/s` Peak Financial & Contract Ingestion)

| Metric | ⛔ Anti-Pattern: Monolithic Full-Page `72B VLM` (`4,096 tok/page`) | ☁️ Option A: `Azure AI Document Intelligence / Mistral OCR API` | ✅ Option B (Recommended ≥`500K` Pages/Day): `8×L40S Layout/OCR + 16×H200 Cropped VLM` | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Effective ViT Visual Tokens / Page** | `4,096 tokens/page` | Managed API | **`384 tokens/page` weighted (`70%` on L40S, `30%` cropped `1,280 tok`)** | **`-90.6%` VLM prefill FLOPs** |
| **P99 Page Processing Latency** | `3,400 ms` | `850 ms` | **`420 ms`** (`35ms` fast lane, `380ms` complex crop lane) | **`-87.6%` tail latency** |
| **Complex Financial Table Accuracy (TEDS)** | `94.1%` (Full-page downscaling blurs tiny digits) | `95.2%` | **`96.8%`** (High-DPI ROI crop + row/column checksum gate) | **`+2.7 pts` TEDS gain** |
| **Self-Hosted GPU Fleet** | `80× H200` | Serverless API | **`16× H200 + 8× L40S = 24 GPUs`** | **`-80.0%` H200 GPUs** |
| **3-Year Total Cost of Ownership (TCO)** | **`$5.76M`** | `$2.74M–$27.38M` (Best below `120K` pages/day) | **`$1.35M`** (`$1.15M H200` + `$0.20M L40S`) | **Saves `$4.41M` (`-76.6%`)** |

---

## 2. Production Landing Checklist

- [ ] **Stage 1 Fast Layout & OCR (`8× L40S`)**: Route `70%` standard text and simple tables through `DocLayout-YOLO + PaddleOCR/GOT-OCR2` in `35ms` without touching `H200` GPUs;
- [ ] **Stage 2 High-DPI ROI Cropping (`16× H200`)**: Crop only `30%` complex tables, charts, and stamped regions into `Qwen2.5-VL-72B-FP8` (`1,280` visual tokens/crop);
- [ ] **Stage 3 Accounting Checksum Verifier**: Validate `Row_Sum == Subtotal` invariants via JSON Schema constrained decoding before committing extracted financial records.
