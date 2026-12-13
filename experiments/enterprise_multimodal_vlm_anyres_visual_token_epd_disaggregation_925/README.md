# Experiment `#925` (`540th` H5 Milestone): Enterprise Multimodal VLM Visual Token Sizer & `EPD` 3-Way Disaggregation

Reproducible analytical model deriving the `28×28 = 784 px/token` `NaViT / AnyRes` visual token formula and comparing Monolithic `TP=8` VLM Serving (`38.4%` ViT TP-barrier idle bubble, `1,840ms` TTFT, `64× H200`, `$4.61M`) against `EPD (Encoder-Prefill-Decode)` 3-Way Disaggregation (`8× L40S ViT` + `8× H100 Prefill` + `12× H200 Decode` = `28 GPUs`, `380ms` TTFT, `11.6ms` ITL, `$1.62M`, saving `$2.99M / -64.9%`).

```bash
python experiments/enterprise_multimodal_vlm_anyres_visual_token_epd_disaggregation_925/run.py
```
