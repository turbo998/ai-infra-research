# Reproducible Model: 200-Tenant Multi-LoRA (`S-LoRA / Punica`) vs. Dedicated SFT Sizer (#794)

- **Chinese FAQ**: [`../../docs/components/enterprise-multi-lora-serving-slora-punica-vs-dedicated-sft-sizer-faq.md`](../../docs/components/enterprise-multi-lora-serving-slora-punica-vs-dedicated-sft-sizer-faq.md)
- **English FAQ**: [`../../docs/components/enterprise-multi-lora-serving-slora-punica-vs-dedicated-sft-sizer-faq.en.md`](../../docs/components/enterprise-multi-lora-serving-slora-punica-vs-dedicated-sft-sizer-faq.en.md)
- **Interactive H5 Study Lab**: [`../../docs/h5/multi-lora-serving-slora-punica-vs-dedicated-sft-lab.html`](../../docs/h5/multi-lora-serving-slora-punica-vs-dedicated-sft-lab.html)
- **Standalone Sizer**: [`../../docs/reports/enterprise-multi-lora-serving-slora-punica-vs-dedicated-sft-sizer.html`](../../docs/reports/enterprise-multi-lora-serving-slora-punica-vs-dedicated-sft-sizer.html)
- **7-Card Deck**: [`../../docs/reports/enterprise-multi-lora-serving-slora-punica-vs-dedicated-sft-sizer-cards.html`](../../docs/reports/enterprise-multi-lora-serving-slora-punica-vs-dedicated-sft-sizer-cards.html)

## Reproduce
```bash
python experiments/enterprise_multi_lora_serving_slora_punica_vs_dedicated_sft_sizer/run.py
python -m unittest tests/test_enterprise_multi_lora_serving_slora_punica_vs_dedicated_sft_sizer.py
```
