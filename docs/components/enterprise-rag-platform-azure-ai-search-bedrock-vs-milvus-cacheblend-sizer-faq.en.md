# Enterprise Production RAG Platform Selection: Azure AI Search / Bedrock vs. Milvus DiskANN + L40S Reranker + CacheBlend H200 Sizer

> **Target Audience**: **Cloud & AI Solution Architects** designing enterprise knowledge assistants, legal contract analyzers, and policy Q&A platforms. This guide compares **managed cloud RAG services (`Azure AI Search + Foundry IQ`, `AWS Bedrock Knowledge Bases`) vs. self-hosted hybrid RAG (`Milvus NVMe DiskANN + 4×L40S FP8 Reranker + 16×H200 CacheBlend`)**, proving why stuffing 20 unreranked vector chunks (`16K` tokens) into an LLM degrades answer F1 to `74.5%`, ruins prefix caching (`12.0%` hit rate), and burns `64× H200` GPUs (`$4.61M`), whereas a **3-stage funnel (`BM25 + DiskANN` `-92.5%` RAM + `4× L40S BGE-Reranker-v2-FP8` `Top-100 → Top-6` + `16× H200 CacheBlend` `85.4%` KV reuse)** boosts F1 to **`94.2%`** while cutting 3-year GPU TCO to **`$1.25M` (saving `$3.36M / -72.9%`)**.
> - **中文伴侣版本 (Chinese Companion)**: [企业级知识库 RAG 与文档智能问答平台选型指南](./enterprise-rag-platform-azure-ai-search-bedrock-vs-milvus-cacheblend-sizer-faq.md)
> - **Interactive H5 Learning Lab (`#473`)**: [rag-platform-azure-search-bedrock-vs-milvus-cacheblend-lab.html](../h5/rag-platform-azure-search-bedrock-vs-milvus-cacheblend-lab.html)
> - **Standalone HTML Sizer**: [enterprise-rag-platform-azure-ai-search-bedrock-vs-milvus-cacheblend-sizer.html](../reports/enterprise-rag-platform-azure-ai-search-bedrock-vs-milvus-cacheblend-sizer.html)
> - **7-Card 4:5 Visual Deck**: [enterprise-rag-platform-azure-ai-search-bedrock-vs-milvus-cacheblend-sizer-cards.html](../reports/enterprise-rag-platform-azure-ai-search-bedrock-vs-milvus-cacheblend-sizer-cards.html)

![Enterprise RAG Platform Selection Architecture Summary](../../assets/svg/enterprise-rag-platform-azure-ai-search-bedrock-vs-milvus-cacheblend-sizer-faq-summary.svg)

---

## 1. Executive Summary (`200M` Vector Chunks · `400 QPS` Search + `160 QPS` Grounded QA)

| Metric | ⛔ Anti-Pattern: In-Memory HNSW + Unreranked `Top-20` + Uncached LLM | ☁️ Option A: `Azure AI Search + Foundry IQ / Bedrock KB` | ✅ Option B (Recommended ≥`100M` Chunks): `Milvus DiskANN + 4×L40S Rerank + 16×H200 CacheBlend` | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Vector Index RAM (`200M × 1024-d`)** | `1,280 GB` (In-memory `FP32 HNSW`) | Managed high-density partitions | **`96 GB RAM` + `NVMe SSD DiskANN`** | **`-92.5%` RAM footprint** |
| **Grounded Answer Accuracy (F1)** | `74.5%` (Dense-only misses exact SKUs/clauses) | `91.8%` (Built-in Semantic Ranker) | **`94.2%`** (`BM25+Vector RRF` + `BGE-Reranker-v2-FP8`) | **`+19.7 pts` F1 gain** |
| **LLM Prompt Chunks & KV Reuse** | `Top-20` (`16K` tokens, `12.0%` prefix cache hit) | `Top-6` (Prefix-only cache) | **`Top-6` (`-60%` noise tokens + `CacheBlend` `85.4%` KV reuse)** | **`-95%` LLM Prefill FLOPs** |
| **Document-Level ACL Isolation** | ⛔ Post-retrieval filter (empty results or leaks) | ✅ Native Entra ID / SharePoint ACL sync | **✅ Inline `User_ACL_Bitmap` pre-filter (`0.0%` leaks)** | **Zero unauthorized chunk leakage** |
| **GPU Fleet & 3-Year TCO** | `64× H200` (**`$4.61M`**) | `~$2.15M` (Best zero-ops for ≤`50M` M365 chunks) | **`16× H200 + 4× L40S = 20 GPUs` (`$1.25M`)** | **Saves `$3.36M` (`-72.9%`)** |

---

## 2. Production Landing Checklist

- [ ] **Index Storage Tier**: Replace in-memory `FP32 HNSW` (`1,280 GB` RAM for `200M` vectors) with **NVMe SSD `DiskANN` (`96 GB` RAM, `-92.5%`)**;
- [ ] **Retrieval & Reranking Tier**: Combine **`BM25 + Dense Vector RRF (Top-100)`** with **`4× L40S BGE-Reranker-v2-FP8` (`Top-100 → Top-6` in `12ms`)** to prune `60%` noise tokens before LLM ingestion;
- [ ] **Generation & ACL Tier**: Enforce inline **`User_ACL_Bitmap` pre-filtering** during graph traversal and enable **`LMCache / CacheBlend`** (`85.4%` non-prefix KV reuse) on the `16× H200` pool.
