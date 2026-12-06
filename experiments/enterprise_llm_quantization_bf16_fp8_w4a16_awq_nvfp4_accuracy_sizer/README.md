# Reproducible Model: Model Quantization (`BF16` vs. `Block-Scaled W8A8 FP8` vs. `W4A16 AWQ` vs. `Blackwell NVFP4`) Sizer (#797)

- **Chinese FAQ**: [`../../docs/components/enterprise-llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-sizer-faq.md`](../../docs/components/enterprise-llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-sizer-faq.md)
- **English FAQ**: [`../../docs/components/enterprise-llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-sizer-faq.en.md`](../../docs/components/enterprise-llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-sizer-faq.en.md)
- **Interactive H5 Study Lab**: [`../../docs/h5/llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-lab.html`](../../docs/h5/llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-lab.html)
- **Standalone Sizer**: [`../../docs/reports/enterprise-llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-sizer.html`](../../docs/reports/enterprise-llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-sizer.html)
- **7-Card Deck**: [`../../docs/reports/enterprise-llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-sizer-cards.html`](../../docs/reports/enterprise-llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-sizer-cards.html)

## Reproduce
```bash
python experiments/enterprise_llm_quantization_bf16_fp8_w4a16_awq_nvfp4_accuracy_sizer/run.py
python -m unittest tests/test_enterprise_llm_quantization_bf16_fp8_w4a16_awq_nvfp4_accuracy_sizer.py
```
