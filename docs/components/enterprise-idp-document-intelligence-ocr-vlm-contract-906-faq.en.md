# Enterprise Intelligent Document Processing (`IDP`), Financial Table & Contract Extraction Architecture & Selection Guide: `Azure AI Document Intelligence` vs. `Mistral OCR` vs. `3-Stage Hybrid VLM Funnel` Sizer (`#906`)

> 🌐 **Language**: **[简体中文 (`enterprise-idp-document-intelligence-ocr-vlm-contract-906-faq.md`)](enterprise-idp-document-intelligence-ocr-vlm-contract-906-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#521`)**: **[Open Enterprise IDP 70/30 Layout Funnel, ROI Cropping & 4-Stack TCO Sizer H5 Lab](../h5/idp-document-intelligence-ocr-vlm-906-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-idp-document-intelligence-ocr-vlm-contract-906-sizer.html](../reports/enterprise-idp-document-intelligence-ocr-vlm-contract-906-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-idp-document-intelligence-ocr-vlm-contract-906-cards.html](../reports/enterprise-idp-document-intelligence-ocr-vlm-contract-906-cards.html)**
> 🔗 **Related Deep Dives**: [12,000-Seat Knowledge Copilot (`#903`)](enterprise-knowledge-search-copilot-m365-glean-hybrid-rag-903-faq.en.md) · [Heterogeneous GPU Fleet (`#896`)](enterprise-heterogeneous-gpu-b200-h200-h100-l40s-mi325x-pd-896-faq.en.md)

![Enterprise IDP & VLM Document Intelligence Selection Summary](../../assets/svg/enterprise-idp-document-intelligence-ocr-vlm-contract-906-faq-summary.svg)

---

## 📌 1. Executive Summary

1. **The `70/30` Three-Stage Layout Funnel Cuts Visual Tokens by `-90.6%` (`4,096 → 384 tok/page`)**:
   - **Stage 1 (`8× L40S` running `DocLayout-YOLO + RapidOCR FP8` in `32 ms/page`)** processes the **`70%` standard text and simple table pages** with zero VLM cost.
   - **Stage 2 (`8× H200` running `Qwen2.5-VL-72B / OlmOCR FP8`)** receives **only ROI-cropped bounding boxes (`1,280` visual tokens instead of `4,096`) for the `30%` complex merged tables, seals, and handwritten clauses**, emitting **`HTML <table>` markup (`rowspan / colspan`)** to lift table `TEDS` accuracy from `76.2%` to **`96.9%`**.
   - **Stage 3 (`8× H200` + deterministic row/column sum verification)** guarantees **`0.0%` silent financial arithmetic errors**.
2. **Production TCO Impact (`3,000,000` Pages/Day · `200 pg/s` Peak)**: Cuts unit cost to **`$0.41 / 1,000 pages`** and shrinks the fleet from `80× H200` (`$5.76M` full-page VLM) to **`16× H200 + 8× L40S = 24 GPUs` (`$1.35M`, saving `$4.41M / -76.6%` vs. full-page VLM and `-$3.58M to -$9.60M` vs. commercial per-page APIs)**.

| Core Metric (`3M` Pages/Day · `200 pg/s` Peak) | ⛔ Legacy OCR Pipeline | ☁️ Commercial Cloud Document APIs | ⚠️ Full-Page `72B VLM` (`80× H200`) | ✅ `70/30 3-Stage Hybrid (8×L40S OCR + 8×H200 ROI-Cropped VLM + 8×H200 Audit)` |
| :--- | :--- | :--- | :--- | :--- |
| **Complex Merged Table `TEDS`** | `76.2%` | `93.5%` | `96.4%` | **`96.9%` (ROI crop + `HTML <table>` `rowspan/colspan`)** |
| **Average Visual Tokens / Page** | `0` | Cloud managed | `4,096 Tokens` | **`384 Tokens` (`-90.6%` average VLM load)** |
| **Per-Page `P95` Latency** | `180 ms` | `1,250 ms` | `3,400 ms` | **`390 ms` (`8.72×` faster than full-page VLM)** |
| **Cost per `1,000` Pages** | `$0.18` (high manual rework) | `$1.50 – $10.00` | `$1.75` | **`$0.41 / 1K Pages`** |
| **Fleet Size & 3-Year Total TCO** | `$0.60M` (`+$6.2M` manual ops) | **`$4.93M – $10.95M`** | `80× H200` (**`$5.76M`**) | **`16× H200 + 8× L40S = 24 GPUs` (`$1.35M`, saves `$4.41M+`)** |

---

## ✅ 2. Pre-Production Checklist

- [ ] **Emit `HTML <table>` (`rowspan/colspan`) instead of Markdown** for complex multi-header financial tables;
- [ ] **Offload `70%` clean pages to `L40S` (`32 ms`) and ROI-crop `30%` complex regions** before calling `H200` VLMs;
- [ ] **Enforce deterministic Python row/column sum checks (`sum(line_items) == total`)** before committing financial records.
