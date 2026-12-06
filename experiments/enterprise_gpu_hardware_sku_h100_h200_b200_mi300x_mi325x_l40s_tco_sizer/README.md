# Reproducible Model: Heterogeneous GPU SKU (`L40S` vs. `H100` vs. `H200` vs. `MI325X` vs. `B200`) TCO Sizer (#811)

- **Chinese FAQ**: [`../../docs/components/enterprise-gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-sizer-faq.md`](../../docs/components/enterprise-gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-sizer-faq.md)
- **English FAQ**: [`../../docs/components/enterprise-gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-sizer-faq.en.md`](../../docs/components/enterprise-gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-sizer-faq.en.md)
- **Interactive H5 Study Lab**: [`../../docs/h5/gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-lab.html`](../../docs/h5/gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-lab.html)
- **Standalone Sizer**: [`../../docs/reports/enterprise-gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-sizer.html`](../../docs/reports/enterprise-gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-sizer.html)
- **7-Card Deck**: [`../../docs/reports/enterprise-gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-sizer-cards.html`](../../docs/reports/enterprise-gpu-hardware-sku-h100-h200-b200-mi300x-mi325x-l40s-tco-sizer-cards.html)

## Reproduce
```bash
python experiments/enterprise_gpu_hardware_sku_h100_h200_b200_mi300x_mi325x_l40s_tco_sizer/run.py
python -m unittest tests/test_enterprise_gpu_hardware_sku_h100_h200_b200_mi300x_mi325x_l40s_tco_sizer.py
```
