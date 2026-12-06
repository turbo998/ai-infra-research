# Enterprise Production Hybrid RAG vs. `GraphRAG / LightRAG` Indexing Cost, Incremental `CDC` & Document-Level `ACL Security Trimming` Sizer Guide (#813)

> **Language / 语言**: [简体中文](./enterprise-rag-vs-graphrag-lightrag-acl-cdc-indexing-tco-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/rag-vs-graphrag-lightrag-acl-cdc-indexing-tco-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-rag-vs-graphrag-lightrag-acl-cdc-indexing-tco-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-rag-vs-graphrag-lightrag-acl-cdc-indexing-tco-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_rag_vs_graphrag_lightrag_acl_cdc_indexing_tco_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise Production RAG vs GraphRAG/LightRAG Indexing Cost, Incremental CDC & ACL Security Trimming Sizer Summary](../../assets/svg/enterprise-rag-vs-graphrag-lightrag-acl-cdc-indexing-tco-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | Option A: Corpus-Wide `Naive GraphRAG` (`Leiden Community Summaries` on All `250M` Chunks) | Option B: Pure Flat `Hybrid RAG` (`Dense + BM25 + Reranker` Only) | Option C: Corpus-Wide Unscoped `LightRAG` | Option D: **`88/12` Intent Router (`88%` Flat Hybrid RAG + `12%` Scoped Domain `LightRAG` + Edge-Level `Roaring-Bitmap ACL` Pruning)** ✅ |
|---|---|---|---|---|
| **Target Enterprise Corpus (`50M` Docs)** | `250M` chunks, `15%/mo` incremental `CDC` churn, `100,000` employees with SharePoint/AD document ACLs, `400 QPS` | Same (`88%` factual/single-hop queries, `12%` multi-hop relational/global synthesis queries) | Same (uses dual-level entity/edge vector graphs to avoid Leiden rebuilds) | Same (builds incremental `LightRAG` graphs only on the `12%` relational domain corpora and tags every edge with source document `ACL Bitsets`) |
| **Initial + Monthly `CDC` Graph Tokens** | **`625.0B` initial + `93.8B/mo` rebuild ❌** (Leiden communities shift on edits, forcing periodic global recomputation) | `0` graph LLM tokens | `310.0B` initial + `46.5B/mo` | **Only `36.2B` initial + `5.4B/mo` ✅ (`-94.2%` graph extraction token reduction; `<3s` incremental CDC updates!)** |
| **Document-Level `ACL` Compliance** | **Critical ACL Leak ❌** (pre-computed community summaries blend confidential M&A/HR facts with public docs) | **`0.0%` Leak ✅** (`Roaring-Bitmap` pre-filter) | Leaks if edges lack source ACLs | **`0.0%` Leak ✅ (`2.1ms` bitwise `Edge_Doc_Bitmap & User_ACL_Bitmap` subgraph pruning before LLM synthesis!)** |
| **Factual F1 / Multi-Hop Global F1** | `91.0%` / `92.4%` (unsafe for multi-ACL prod) | `94.5%` / **`52.0%` ❌** (fails 5-hop relational chains) | `93.8%` / `90.8%` | **`94.5%` ✅ / `91.6%` ✅ (`+39.6 pts` multi-hop gain with zero ACL leak!)** |
| **Total Fleet & 3-Year TCO (`400 QPS`)** | **`72× H200` (`$5.67M` ❌)** (`64` indexing + `8` serving) | `8× H200` (`$0.63M` · fails multi-hop) | **`36× H200` (`$2.84M`)** | **`14× H200` (`8` serving + `6` incremental `LightRAG` = `$1.10M`, saving `$4.57M / -80.6%` vs. Naive GraphRAG!)** |

---

## 2. Core Architectural Deep Dive: Why Pre-Computed `GraphRAG` Community Summaries Break Enterprise `ACL`s & How `Scoped LightRAG + Bitset ACL` Solves It

### Q1: Why do pre-computed Leiden community summaries cause P0 data leaks in permissioned enterprise corpora?
In enterprise SharePoint/Confluence repositories, different documents mentioning the same entity (e.g., `"Project Titan"` or `"Supplier X"`) have vastly different access control lists (`ACLs`). If `GraphRAG` pre-summarizes an entire Leiden community into a static text report at indexing time, confidential facts from restricted documents are baked permanently into the summary text. Instead, **every graph node and relationship edge must retain its `source_doc_id` bitset**, and subgraph traversal must filter edges dynamically at query time via **`Edge_Doc_Bitmap & User_ACL_Bitmap != 0` (`2.1ms` using `Roaring Bitmaps`)** before any context reaches the LLM.

### Q2: How does `88/12` Scoped `LightRAG` cut graph indexing and `CDC` maintenance TCO by `-80.6%` (`$5.67M ➔ $1.10M`)?
- **`88%` of enterprise queries** are answered at `94.5%` F1 by flat `NVMe DiskANN + BM25 + MIG Reranker` (`#796`).
- Scoping **`LightRAG` dual-level entity/edge extraction (`7B FP8` extractor)** to the **`12%` high-value relational domains** (architecture topology, supply-chain dependencies, legal entity ownership, incident root-cause graphs) cuts extraction tokens by **`-94.2%` (`625B ➔ 36.2B`)**, eliminates global Leiden rebuilds (`<3s` incremental edge upsert/delete), and reduces the total fleet from `72× H200` to **`14× H200` (`$1.10M`)**.

---

## 3. Quantitative Decision Matrix (`50M` Docs / `250M` Chunks · `15%/Mo` CDC · `400 QPS`)

| Metric | Option A: Corpus-Wide `Naive GraphRAG` | Option B: Flat `Hybrid RAG` Only | Option C: Corpus-Wide `LightRAG` | Option D: **`88/12` Hybrid + Scoped `LightRAG` + Bitset `ACL`** ✅ |
|---|---|---|---|---|
| **Initial + Monthly `CDC` Tokens** | `625B` + `93.8B/mo` ❌ | `0` | `310B` + `46.5B/mo` | **`36.2B` + `5.4B/mo` ✅ (`-94.2%`)** |
| **Incremental `CDC` Freshness** | `24–72 hours` ❌ | `< 2 seconds` | `< 3 seconds` | **`< 3 seconds` ✅** |
| **Cross-Tenant `ACL` Leakage Risk** | **High (`>18%` summary bleed ❌)** | `0.0%` ✅ | Requires edge ACLs | **`0.0%` ✅ (`2.1ms` Roaring-Bitmap edge filter)** |
| **Single-Hop / Multi-Hop `Answer F1`** | `91.0%` / `92.4%` | `94.5%` / `52.0%` ❌ | `93.8%` / `90.8%` | **`94.5%` ✅ / `91.6%` ✅** |
| **Total Fleet & 3-Year TCO** | `72× H200` (`$5.67M` ❌) | `8× H200` (`$0.63M`) | `36× H200` (`$2.84M`) | **`14× H200` (`$1.10M` · Saves `$4.57M / -80.6%`)** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Never Pre-Compute Cross-Document Community Summaries Across Mixed-ACL Documents**: Enforce query-time `Roaring-Bitmap` ACL filtering on every retrieved chunk and graph edge before LLM synthesis.
- [ ] **2. Use Incremental `LightRAG` Edge Vectors Instead of Global Leiden Rebuilds**: Support `<3s` real-time document additions, edits, and permission revocations.
- [ ] **3. Scope Graph Extraction to the `10%–15%` Relational Domain Corpora Using a Fine-Tuned `7B FP8` Extractor**: Avoid burning `64` GPUs extracting graphs from ephemeral logs and routine emails.
