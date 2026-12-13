# Enterprise High-Throughput Offline Batch Inference & Synthetic Data Factory (**`Batch API` vs. `Ray Data + Global Prefix Sorting`**) Sizer (`#962`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-offline-batch-prefix-sorting-factory-962-faq.md`)](enterprise-offline-batch-prefix-sorting-factory-962-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#577`)**: **[Open Global Lexicographical Prefix Sorting (14%→86% Cache Hit, 3.4× Throughput) Calculator & Nighttime Borrowed Pool Sizer H5 Lab](../h5/offline-batch-prefix-sorting-factory-962-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-offline-batch-prefix-sorting-factory-962-sizer.html](../reports/enterprise-offline-batch-prefix-sorting-factory-962-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-offline-batch-prefix-sorting-factory-962-cards.html](../reports/enterprise-offline-batch-prefix-sorting-factory-962-cards.html)**
> 🔗 **Related Deep Dives**: [Prefix Caching & 4-Stage Prompt (`#942`)](enterprise-prefix-caching-radix-cacheblend-template-942-faq.en.md) · [K8s Kueue Tidal GPU Borrowing (`#951`)](enterprise-k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-faq.en.md)

![Enterprise Offline Batch & Global Prefix Sorting Summary](../../assets/svg/enterprise-offline-batch-prefix-sorting-factory-962-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Feeding Batch Tables in Natural Row Order Destroys Throughput (`14%` Prefix Cache Hit)**:
   - Streaming unsorted Parquet rows into `vLLM / SGLang` interleaves unrelated templates and documents, causing constant HBM KV cache thrashing (`14.0%` cache hit, `2,850 tok/s/GPU`, requiring a dedicated `48× H200 = $3.46M` batch cluster).
2. **`ORDER BY (template_id, doc_id)` Global Lexicographical Prefix Sorting (`3.40×` Throughput) + Nighttime Borrowed Pool (`0` Dedicated GPUs, Saving `-$3.34M`)**:
   - Sorting batch datasets by shared prefix before inference clusters identical prompts together in time and routes them to the same worker — lifting `Radix Prefix Cache` hit rate from `14.0%` to **`86.0%`** and boosting per-GPU throughput **`3.40×` (`2,850 → 9,690 tok/s/GPU`)**;
   - At `3.40×` higher speed, the entire daily batch completes in **`6.5 hours` (`22:00–04:30`)** on **`32` idle online serving GPUs borrowed overnight via `K8s Kueue`** (`0` dedicated batch GPUs needed, saving **`-$3.34M / -96.5%`** after marginal power).

| Batch Execution Strategy (`2.5T Tokens/Month`) | Prefix Cache Hit Rate | Effective `tok/s/GPU` | Daily Wall-Clock | 3-Year Dedicated TCO |
| :--- | :--- | :--- | :--- | :--- |
| **1. Unsorted Dedicated Batch Cluster (`48× H200`)** | `14.0%` (KV thrashing) | `2,850 tok/s` | `14.8 hours` | **`$3.46M`** |
| **2. Cloud Managed `Batch API` (`50%` Discount, 24h SLA)** | Provider-managed | Cloud quota | `6–24 hours` | `$2.16M` |
| **3. `Ray Data Global Prefix Sort` + `32` Nighttime Borrowed GPUs** | **`86.0%`** | **`9,690 tok/s` (`3.40×`)** | **`6.5 hours` (Overnight)** | **`$0.12M` (`0` new GPUs, saves `-$3.34M`)** |

---

## ✅ 2. Pre-Production Checklist

- [ ] Always run **`ORDER BY (system_prompt_hash, document_id)`** in `Spark / Ray Data / DuckDB` before batch LLM inference and partition-route sorted buckets to sticky `SGLang / vLLM` workers with `max_num_batched_tokens = 16384`.
