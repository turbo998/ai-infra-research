# Experiment `#707`: Enterprise Multimodal Marketing Content Studio & E-Commerce Asset Factory (`Adobe Firefly / GenStudio` vs. `Cloud APIs` vs. `10/90 Hybrid Self-Hosted Flux/Video-DiT + VLM Brand/C2PA Gate`) Sizer

Reproducible analytical model sizing a `1.2M`-assets/month (`1.0M` localized product images + `200K` short videos across `20` countries) marketing content pipeline.

## Run & Verify

```bash
python experiments/enterprise_multimodal_marketing_content_studio_firefly_cloud_comfyui_sizer/run.py
python -m unittest tests/test_enterprise_multimodal_marketing_content_studio_firefly_cloud_comfyui_sizer.py
```

## Key Quantitative Outputs (`results.json`)

- **10 / 90 IP-Tiered Hybrid Studio (`Scheme C`)**: Routes `10%` Hero campaign visuals to IP-indemnified `Adobe Firefly Services` and `90%` high-volume SKU background replacement/localization to an `8× L40S + 8× H200` (`Flux.1-FP8 + ControlNet + Wan/HunyuanVideo FP8 + Qwen2.5-VL-7B Brand/OCR Gate + C2PA Signing`) cluster.
- **3-Year TCO Savings**: Cuts blended cost per asset from `$0.150` to **`$0.040` (`-73.4%`)** and 3-year TCO from `$6,480,000` to **`$1,724,112` (saving `$4,755,888`)** with `0.05%` brand defect escape.
