# Experiment `#942`: Enterprise Prefix Caching (`RadixAttention`), Static-First Prompt Engineering & `CacheBlend` Sizer

Reproducible analytical model for `#942` (`#557` H5 Lab): quantifies chained block-hash invalidation (`14.5%` hit when dynamic timestamps sit at Line 1) vs. 4-stage Static-First templates (`68.0%`) + `CacheBlend` `15%` selective cross-attention recompute (`89.4%` reuse, `2,150 → 210 ms` `P99 TTFT`, shrinking `96 → 24× H200` and saving `$5.18M`).

```powershell
python experiments\enterprise_prefix_caching_radix_cacheblend_template_942\run.py
python -m unittest tests\test_enterprise_prefix_caching_radix_cacheblend_template_942.py
```
