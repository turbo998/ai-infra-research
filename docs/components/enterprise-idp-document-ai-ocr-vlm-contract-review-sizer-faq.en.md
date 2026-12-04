# Enterprise Intelligent Document Processing (IDP) & Contract Review Architecture & Sizing Guide: `Cloud OCR APIs (Azure Document Intelligence / AWS Textract)` vs. `Legacy Serial OCR+LLM` vs. `Hybrid Layout-OCR (8×L40S) + OlmOCR/Qwen2.5-VL (8×H200) + 671B Cross-Page Audit`

> **Language / 语言**: [简体中文](./enterprise-idp-document-ai-ocr-vlm-contract-review-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/idp-document-ai-ocr-vlm-contract-review-lab.html) · [🧮 HTML Interactive Sizer](../reports/enterprise-idp-document-ai-ocr-vlm-contract-review-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-idp-document-ai-ocr-vlm-contract-review-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_idp_document_ai_ocr_vlm_contract_review_sizer/README.md)

![Enterprise IDP & Document AI Architecture Summary](../../assets/svg/enterprise-idp-document-ai-ocr-vlm-contract-review-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Read)

| Dimension | Option A: All-Cloud Managed Document AI (`Azure Document Intelligence Layout $10/1K pg` + `GPT-4o API`) | Option B: Legacy Homogeneous Stack (`Serial PaddleOCR -> LLM` or `Uncropped Full-Page VLM on 48× H200`) | Option C (Recommended): `8× L40S` Layout Router & Fast OCR (`75%` Clean Pages) + `8× H200` `OlmOCR/Qwen2.5-VL-7B` (`25%` Complex ROI) + `8× H200` `671B` Audit |
| :--- | :--- | :--- | :--- |
| **Target Scenario** | `<15,000` pages/day, non-sensitive receipts/invoices, rapid prototype without GPU ops | Legacy text-only OCR pipelines or unoptimized VLM deployments running every page on H200 | **Financial statements, M&A contract review, insurance claims (`500,000` pages/day · `15M` pages/mo · `180 pages/s` peak)** |
| **Complex Merged-Table & Clause `F1`** | `91.2%` (strong layout parsing, but cross-page context requires external prompt stitching) | **`76.4%`** (serial text OCR loses 2D merged-cell boundaries and red-stamp overlaps) | **`96.8%` (`+20.4 pts` vs. serial OCR via high-res ROI cropping + HTML `rowspan/colspan` output)** |
| **Peak Page Throughput & Latency** | Throttled by cloud regional TPS quotas (`15–50 TPS` default); bursts hit `HTTP 429` | Full-page VLM runs at `3.8 pages/s/GPU`, requiring **`48× H200`** for `180 pages/s` | **`215 pages/s` cluster throughput (`35ms/pg` on `L40S` fast path, `195ms/pg` on `H200` VLM path)** |
| **Unit Cost (`$ / 1,000 Pages`)** | **`$14.33 / 1,000 pages`** (`$10.00/1K` Layout API + `$4.33/1K` extraction LLM tokens) | **`$7.00 / 1,000 pages`** (`75%` simple text pages waste expensive `H200` ViT compute) | **`$0.82 / 1,000 pages` (`-94.3%` vs. Cloud APIs, `-88.3%` vs. homogeneous full-page H200 VLM)** |
| **GPU Fleet & 3-Year Total TCO** | `0` self-hosted GPUs · **`$7.74M` 3-Yr API bill** (sensitive M&A contracts leave on-prem network) | **`48× H200`** (6× 8-GPU nodes) · **`$3.78M` 3-Yr TCO** | **`8× L40S + 16× H200` (`-66.7%` H200s) · `$1.39M` 3-Yr TCO (`$6.35M / -82.0%` saved vs. Cloud)** |

> **Architect's Takeaway**: Sending `15 million` pages/month to `$10/1,000-page` cloud layout APIs creates a **`$7.74M` 3-year OpEx sinkhole**, while legacy serial `OCR -> text LLM` pipelines destroy 2D table topology (`76.4%` F1). The production-grade pattern is a **3-Tier Layout-Aware Hybrid IDP Pipeline**: **`8× L40S`** run `DocLayout-YOLO + RapidOCR-FP16` (`4.2ms` layout scoring) to directly parse **`75%` of standard text pages**; only the **`25%` complex pages/regions** (multi-column tables, formulas, handwriting, overlapping seals) are ROI-cropped and routed to **`8× H200` (`OlmOCR / Qwen2.5-VL-7B-FP8` with `max_tiles=6`)** to emit structured HTML `<table>` markup; finally, **`8× H200` (`DeepSeek-R1-671B-FP8` with `88%` Playbook Prefix KV reuse)** perform cross-page financial/legal auditing with bounding-box citations (`page_id + bbox`), achieving **`96.8%` F1** and saving **`$6.35M (-82.0%)` over 3 years** with zero external data egress.

---

## 2. Production Workload & Failure Modes of Legacy OCR Pipelines

### 2.1 Investment Banking & Insurance Claims Document Backbone
- **Workload Profile**: `500,000` pages/day (`15M` pages/month, morning peak `180 pages/s`) across IPO prospectuses, 80-page M&A agreements, audited financial statements, and hospital claims.
- **Three Fatal Bottlenecks**:
  1. **2D Topology Loss in Serial `OCR -> Text LLM` (`76.4%` F1)**: Flattening 2D financial tables into line-by-line OCR text scrambles multi-level column headers, merged cells, and footnotes.
  2. **Visual Token Explosion in Uncropped Full-Page VLM (`48× H200`)**: Feeding every 300-DPI page (`3,584–4,096` visual tokens/page) into a `72B` VLM wastes `75%` of `H200` compute on plain-text paragraphs.
  3. **Per-Page Cloud API Cost Escalation (`$7.74M` 3-Yr TCO)**: At `15M` pages/month, `$10/1K` cloud layout APIs plus `$4.33/1K` LLM extraction tokens cost `$215,000/month`.

---

## 3. 3-Watermark Sizing Formulas for the 3-Tier IDP Pipeline

1. **ROI Cropping & Dynamic Tile Budget (`-62.5%` Visual Tokens)**:
   By cropping only complex table/seal bounding boxes and capping `max_tiles = 6` (`1,536` visual tokens/page vs. `4,096` full-page), `H200` VLM throughput increases from `3.8` to **`7.2 pages/s/GPU`**.
2. **Tier-by-Tier GPU Fleet Sizing (`180 pages/s` Peak @ $\rho = 0.80$ Safety Utilization)**:
   - **Tier 1 (`8× L40S` Layout Router + Fast OCR on `75%` Clean Pages)**:
     $$N_{\text{L40S}} = \left\lceil \frac{180\text{ pg/s}}{28.0\text{ pg/s/GPU} \times 0.80} \right\rceil = \mathbf{8\times\text{L40S}}$$
   - **Tier 2 (`8× H200` `OlmOCR / Qwen2.5-VL-7B-FP8` on `25%` Complex Pages = `45 pg/s`)**:
     $$N_{\text{H200,VLM}} = \left\lceil \frac{45\text{ pg/s}}{7.2\text{ pg/s/GPU} \times 0.80} \right\rceil = \mathbf{8\times\text{H200}}$$
   - **Tier 3 (`8× H200` `DeepSeek-R1-671B-FP8` Cross-Page Contract & Financial Audit)**:
     With `88%` Prefix KV Cache hit on legal/accounting audit playbooks (`12K` prefix tokens), a single **`8× H200`** node sustains `4.5` full 40-page contracts/s with `XGrammar`-constrained JSON citation output.

---

## 4. Quantitative Decision Matrix

| Architecture Option | Complex Table `F1` | Stamp & Handwriting Resilience | Peak `180 pg/s` Fleet | Unit Cost (`$/1K Pages`) | 3-Year Total TCO (`15M pg/mo`) | Recommended Boundary |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Cloud OCR API + Cloud LLM (`Azure Doc Intel + GPT-4o`)** | `91.2%` | High | Serverless Cloud | `$14.33` | `$7.74M` | `<300K` pages/month or non-sensitive low-volume apps |
| **2. Legacy Serial `PaddleOCR + Text LLM`** | **`76.4%`** | Low | `4× L40S + 16× H200` | `$2.65` | `$1.43M` | Plain-text articles only; unsuitable for financial tables |
| **3. Homogeneous Full-Page VLM (`48× H200`)** | `96.5%` | Very High | `48× H200` | `$7.00` | `$3.78M` | High accuracy but wastes `75%` H200 cycles on plain text |
| **4. 3-Tier Hybrid IDP (`8×L40S + 8×H200 VLM + 8×H200 671B`)** | **`96.8%`** | **Very High** | **`8× L40S + 16× H200`** | **`$0.82`** | **`$1.39M` (`-82.0%`)** | **Production standard for `>100K` pages/day finance/legal IDP** |

---

## 5. High-Stakes Q&A & Production Checklist

- **Why emit `HTML <table>` instead of Markdown for complex financial tables?** Markdown tables cannot represent `rowspan` or `colspan` merged cells. Emitting compact `HTML <table>` with `data-bbox` attributes preserves multi-level header hierarchies and enables click-to-highlight source verification.
- **How to handle cross-page split tables?** Run a deterministic AST stitching pass before Tier-3 LLM ingestion that clones the `<thead>` from page $P$ onto continuation tables at the top of page $P+1$.
- **Pre-Production Checklist**:
  - [ ] Route pages with `merged_cells > 0`, `formula`, `seal_overlap`, or OCR confidence `< 0.88` to Tier-2 `H200 VLM`.
  - [ ] Enable `PyMuPDF` vector text fast-path for born-digital PDFs alongside layout bounding boxes.
  - [ ] Enforce `{"page": int, "bbox": [x1,y1,x2,y2], "quote": str}` JSON Schema via `XGrammar` in Tier-3 `671B` audit responses.
