# Experiment `#968`: Enterprise Document Parsing & `VLM OCR` Page-Level Complexity Router Sizer

Reproducible analytical model for `#968` (`#583` H5 Lab): evaluates a page-level complexity router (`0.8 ms` PDF object inspection offloading `78%` born-digital pages to CPU `PyMuPDF4LLM` and routing `22%` complex table/scan pages to `8× L40S` running `MinerU + Qwen2.5-VL-7B / OlmOCR FP8`), achieving `96.8%` Table `TEDS` accuracy while cutting 3-year TCO from `$2.30M` (`32× H200` all-VLM) to `$0.28M` (`-$2.02M / -87.8%`).

```powershell
python experiments\enterprise_document_ocr_vlm_complexity_routing_968\run.py
python -m unittest tests\test_enterprise_document_ocr_vlm_complexity_routing_968.py
```
