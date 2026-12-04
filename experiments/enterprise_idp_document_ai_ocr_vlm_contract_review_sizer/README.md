# Experiment `#766`: Enterprise Intelligent Document Processing (IDP) & Contract Review Sizer

Reproducible capacity & 3-year TCO model comparing **All-Cloud Managed Document AI (`Azure Document Intelligence + GPT-4o`)**, **Legacy Serial OCR / Homogeneous Full-Page `48× H200` VLM**, and the **3-Tier Layout-Aware Hybrid IDP Pipeline (`8× L40S` Layout/RapidOCR + `8× H200` `OlmOCR/Qwen2.5-VL-7B` + `8× H200` `671B` Contract Audit)** across `500,000` pages/day (`15M` pages/month, `180 pages/s` peak).

## Run

```bash
python experiments/enterprise_idp_document_ai_ocr_vlm_contract_review_sizer/run.py
```
