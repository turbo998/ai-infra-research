# Experiment #709: Enterprise IDP & Contract Extraction Selection (`Azure Document Intelligence` vs `AWS Textract` vs `Google DocAI` vs `Hybrid VLM`) & Page/sec GPU Sizer

Reproducible 3-year TCO, table F1, cross-page recall, and `4× L40S + 12× H200` `70/30` confidence-routed IDP capacity model (`5M pages/month`, `$5.40M → $1.17M`, `-78.4%`).

```bash
python experiments/enterprise_idp_contract_extraction_azure_textract_vlm_sizer/run.py
```
