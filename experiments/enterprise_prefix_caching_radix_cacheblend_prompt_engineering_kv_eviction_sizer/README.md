# Experiment #843: Enterprise Prefix Caching (`RadixAttention`), Non-Prefix KV Reuse (`CacheBlend`) & Prompt Canonicalization Sizer

Reproduces the quantitative metrics for Guide `#843` (`enterprise-prefix-caching-radix-cacheblend-prompt-engineering-kv-eviction-sizer-faq.md`):
- **Static-First Prompt Canonicalization + `CacheBlend` Non-Prefix KV Fusion + KV-Aware Gateway Routing (`500 QPS @ 24K`)**: Lifts effective KV Cache reuse from `14.5%` (broken by line-1 dynamic timestamps and unordered RAG chunks) to **`89.4%` (`+74.9 pts`)**.
- **TTFT & Fleet Impact**: Cuts uncached Prefill from `21,012` to **`2,605` tokens/request**, accelerating `P99 TTFT` **`10.24×` (`2,150 → 210ms`)** and shrinking the serving fleet from `96× H200` (`$6.91M`) to **`24× H200` (`$1.73M`, saving `$5.18M / -75.0%` over 3 years)**.
