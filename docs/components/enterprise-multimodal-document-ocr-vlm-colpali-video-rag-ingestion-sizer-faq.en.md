# Enterprise Multimodal Document Ingestion (`OCR / VLM / ColPali`) & `pHash` Video-RAG Selection & Capacity Sizer Guide (#804)

> **Language / 语言**: [简体中文](./enterprise-multimodal-document-ocr-vlm-colpali-video-rag-ingestion-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/multimodal-document-ocr-vlm-colpali-video-rag-ingestion-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-multimodal-document-ocr-vlm-colpali-video-rag-ingestion-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-multimodal-document-ocr-vlm-colpali-video-rag-ingestion-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_multimodal_document_ocr_vlm_colpali_video_rag_ingestion_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise Multimodal Document OCR vs VLM vs ColPali & pHash Video-RAG Ingestion Sizer Summary](../../assets/svg/enterprise-multimodal-document-ocr-vlm-colpali-video-rag-ingestion-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | Option A: Legacy Text/OCR Only (`PP-OCR / Tesseract` · Fails on Complex Tables & Charts) | Option B: Brute-Force `72B VLM` on 100% of Pages + `1-FPS` Video Sampling | Option C: Uniform `7B VLM` on All Pages + `0.2-FPS` Video Sampling | Option D: **3-Tier Complexity Router (`72%` Native/OCR + `20%` `3B/7B` Table VLM + `8%` `ColPali + 72B VLM`) + `pHash` Keyframe Video-RAG (`-92.8%` Frames)** ✅ |
|---|---|---|---|---|
| **Target Monthly Ingestion Volume** | **`10 Million` PDF pages/mo** (`72%` standard text, `20%` complex merged-cell tables, `8%` dense charts/CAD) + **`50,000` hours/mo** of enterprise video | Same (renders every page to `1,600` visual tokens and extracts `3,600` frames/hour = `180M` frames/mo) | Same (uses a single `7B` VLM across all pages and fixed 5-second video frames) | Same (`2ms` layout router dispatches each page to the lightest sufficient tier; `64-bit pHash` Hamming $>6$ deduplicates video to `260` keyframes/hour) |
| **Table & Chart RAG Accuracy (`Answer F1`)** | **`68.4%`** ❌ (destroys `rowspan/colspan` tables and ignores charts) | **`94.6%`** ✅ (accurate but financially unsustainable) | **`85.2%`** ⚠️ (hallucinates dense multi-axis chart values) | **`94.8%` ✅ (`ColPali` late-interaction visual patch indexing + selective `72B VLM` chart reading)** |
| **Monthly Visual Tokens Processed** | `0` | **`304.0B` visual tokens/mo** (`16.0B` docs + `288.0B` video ❌) | `73.6B` visual tokens/mo | **`23.7B` visual tokens/mo ✅ (`-92.2%` reduction in total visual compute!)** |
| **Mean Latency per Document Page** | `22 ms / page` | **`1,850 ms / page`** ❌ | `210 ms / page` | **`78 ms / page` weighted mean ✅ (`23.7×` faster than brute-force `72B VLM`)** |
| **Total Fleet & 3-Year TCO** | `8× H200` (`$0.63M` · fails accuracy gate ❌) | **`156× H200` (`96` doc + `60` video = `$12.29M` ❌)** | **`48× H200` (`$3.78M`)** | **`20× H200` (`14` doc + `6` video = `$1.58M`, saving `$10.71M / -87.2%` over 3 years!)** |

---

## 2. Core Architectural Deep Dive: `72/20/8` Document Complexity Routing, `ColPali` Visual Patches & `pHash` Video Deduplication

### Q1: How does the `72 / 20 / 8` 3-Tier Complexity Router speed up PDF ingestion by `23.7×` while achieving `94.8%` Answer F1?
1. **Tier 1 (`72%` Clean Digital/Simple Pages ➔ `18 ms/page`)**: Handled via `PDFium / Docling` + `PP-OCRv4` on `MIG 1g.18gb`.
2. **Tier 2 (`20%` Complex Merged-Cell Financial Tables ➔ `140 ms/page`)**: Dispatched by a `2ms` `DocLayout-YOLO` classifier to compact **`3B/7B` table-specialized VLMs (`MinerU / OlmOCR / Granite-Docling FP8`)** emitting structured HTML `<table>` (`rowspan/colspan`) blocks.
3. **Tier 3 (`8%` Dense Charts / Engineering Diagrams)**: Indexed via **`ColPali / ColQwen2` binary-quantized visual patch embeddings** and parsed on demand by **`72B VLM (FP8)`** — shrinking the document ingestion fleet from `96× H200` to **`14× H200` (`-85.4%`)**.

### Q2: How does `pHash + Whisper ASR` keyframe deduplication cut Video-RAG GPUs by `90.0%` (`60 ➔ 6× H200`)?
Instead of sampling `1 FPS` (`3,600` frames/hour, where `92.8%` of meeting/training slides are static duplicates), computing a **`64-bit DCT Perceptual Hash (`pHash`)`** and retaining frames only when **$\text{Hamming}(H_t, H_{t-1}) > 6$** aligned to `Whisper-Turbo` transcript segments reduces visual VLM frames to **`260 keyframes/hour` (`-92.8%`)**, cutting total multimodal ingestion TCO from `$12.29M` to **`$1.58M` (`-$10.71M / -87.2%`)**.

---

## 3. Quantitative Decision Matrix (`10M` PDF Pages/Mo + `50,000` Video Hours/Mo)

| Metric | Option A: Legacy OCR Only | Option B: Brute-Force `72B VLM` + `1-FPS` | Option C: Uniform `7B VLM` + `0.2-FPS` | Option D: **3-Tier Doc Router + `ColPali` + `pHash` Video** ✅ |
|---|---|---|---|---|
| **Mean Latency per PDF Page** | `22 ms` | `1,850 ms` ❌ | `210 ms` | **`78 ms` ✅ (`23.7×` faster)** |
| **Video Frames Indexed per Hour** | N/A | `3,600 frames/hr` ❌ | `720 frames/hr` | **`260 frames/hr` ✅ (`-92.8%` via `pHash > 6`)** |
| **Monthly Visual Tokens** | `0` | `304.0B / mo` ❌ | `73.6B / mo` | **`23.7B / mo` ✅ (`-92.2%`)** |
| **Table & Chart `Answer F1`** | `68.4%` ❌ | `94.6%` | `85.2%` ⚠️ | **`94.8%` ✅** |
| **Total Fleet & 3-Year TCO** | `8× H200` (`$0.63M` ❌) | `156× H200` (`$12.29M` ❌) | `48× H200` (`$3.78M`) | **`20× H200` (`$1.58M` · Saves `$10.71M / -87.2%`)** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Place a `2ms` `DocLayout-YOLO` Complexity Router in Front of All VLM Ingestion Pipelines**: Never send `100%` of clean digital PDF pages through a `72B VLM`.
- [ ] **2. Emit HTML `<table>` (`rowspan/colspan`) for Financial Tables and Use `ColPali` Binary Visual Patch Vectors for Charts**: Preserve 2D table structure and visual diagrams.
- [ ] **3. Enforce `64-bit pHash` (`Hamming > 6`) + `Whisper` Transcript Alignment Before Video VLM Captioning**: Cut redundant video frames by `92.8%`.
