# Enterprise Document Intelligence & Multimodal `VLM OCR` Ingestion (**`Azure Document Intelligence` vs. `MinerU / OlmOCR / Qwen2.5-VL` vs. `Page-Level Complexity Router`**) Sizer (`#968`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-document-ocr-vlm-complexity-routing-968-faq.md`)](enterprise-document-ocr-vlm-complexity-routing-968-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#583`)**: **[Open 30M-Page/Mo Page-Level Complexity Router Calculator, MinerU vs. OlmOCR vs. Cloud API Matrix & Table TEDS H5 Lab](../h5/document-ocr-vlm-complexity-routing-968-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-document-ocr-vlm-complexity-routing-968-sizer.html](../reports/enterprise-document-ocr-vlm-complexity-routing-968-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-document-ocr-vlm-complexity-routing-968-cards.html](../reports/enterprise-document-ocr-vlm-complexity-routing-968-cards.html)**
> 🔗 **Related Deep Dives**: [Enterprise RAG 2.0 Platform Selection (`#950`)](enterprise-milestone-950-rag20-platform-40round-atlas-faq.en.md) · [Multimodal EPD Cluster (`#949`)](enterprise-long-context-multimodal-cluster-selection-949-faq.en.md)

![Enterprise Document Parsing & VLM OCR Ingestion Summary](../../assets/svg/enterprise-document-ocr-vlm-complexity-routing-968-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Rendering `100%` of PDF Pages into a `VLM` (`32× H200 = $2.30M`) or Commercial Layout API (`$3.60M`) Wastes `87.8%` at Scale (`30M Pages/Month`)**:
   - Across enterprise annual reports, legal contracts, and SOP manuals, **`78%` of individual pages are born-digital single-column text**, while only **`22%` contain complex borderless/merged tables, multi-column layouts, formulas, or scanned stamps**.
2. **Page-Level Complexity Router (`78% CPU PyMuPDF4LLM Fast-Path + 22% 8×L40S MinerU / Qwen2.5-VL / OlmOCR Deep-Path`, Saving `-$2.02M / -87.8%`)**:
   - Inspecting each PDF page's object tree in `0.8 ms` to route born-digital text pages to **CPU `PyMuPDF4LLM` (`$0` GPU cost)** and sending only the `22%` complex table/scan pages to **`8× L40S` (`MinerU + Qwen2.5-VL-7B / OlmOCR FP8`)** achieves **`96.8%` Table `TEDS` accuracy** while cutting 3-year ingestion TCO from `$2.30M` (`32× H200` all-VLM) to **`$0.28M` (`-$2.02M / -87.8%`)**.

| Ingestion Strategy (`30M Pages/Month` · `1.08B Pages/3-Yr`) | Complex Table `TEDS` Score | Pages Sent to GPU `VLM` | 3-Year Total TCO | Best Enterprise Fit |
| :--- | :--- | :--- | :--- | :--- |
| **1. Naive CPU `PyPDF` Only** | `54.0%` (Mangles tables/columns) | `0.0%` | `$0.08M` (Unusable for finance/RAG) | Plain unformatted logs only |
| **2. Commercial Cloud Layout API (`$3.5–$10/1K` pp)** | `96.5%` | Cloud-managed | **`$3.60M`** | Low-volume `<500K` pages/month |
| **3. `100%` Self-Hosted `VLM OCR` (`32× H200`)** | `97.1%` | `100.0%` | `$2.30M` | Pure historical scan archives |
| **4. Page-Level Complexity Router (`CPU + 8× L40S VLM`)** | **`96.8%`** | **`22.0%`** | **`$0.28M` (Saves `-$2.02M / -87.8%`)** | **High-volume enterprise RAG & financial ingestion** |

---

## ✅ 2. Pre-Production Checklist

- [ ] Render complex merged tables as **HTML `<table>` (`rowspan / colspan`)** rather than flat Markdown pipes, and automatically prepend the table header row and unit scale (e.g., `"in $ Millions"`) to every split table chunk.
