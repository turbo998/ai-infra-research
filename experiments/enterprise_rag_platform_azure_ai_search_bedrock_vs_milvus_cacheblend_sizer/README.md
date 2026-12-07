# Experiment #858: Enterprise Production RAG Platform (`Azure AI Search / Bedrock` vs. `Milvus DiskANN + 4×L40S Reranker + 16×H200 CacheBlend`) Sizer

Reproduces the quantitative metrics for Guide `#858` (`enterprise-rag-platform-azure-ai-search-bedrock-vs-milvus-cacheblend-sizer-faq.md`):
- **3-Stage Hybrid Retrieval + Reranking + `CacheBlend` Non-Prefix KV Reuse (`200M` Chunks · `400 QPS` Search + `160 QPS` QA)**: Uses NVMe `DiskANN` (`1,280 → 96 GB` RAM, `-92.5%`), `4× L40S` `BGE-Reranker-v2-FP8` (`Top-100 → Top-6` pruning `-60%` noise tokens, lifting Answer F1 from `74.5%` to **`94.2%`**), and `CacheBlend` (`85.4%` KV reuse across non-prefix chunks).
- **Fleet & 3-Year TCO Impact**: Compresses LLM serving hardware from `64× H200` (`$4.61M`) to **`16× H200 + 4× L40S = 20 GPUs` (`$1.25M`, saving `$3.36M / -72.9%` over 3 years)**.
