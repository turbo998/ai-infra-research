# Enterprise GraphRAG Selection: Full-LLM Global Map-Reduce vs. LazyGraphRAG / LightRAG Hybrid Sizer

> **Target Audience**: **Cloud & AI Solution Architects** designing multi-hop legal/financial due-diligence, supply-chain risk contagion, and cross-corpus thematic synthesis platforms. This guide compares **first-generation full-LLM `GraphRAG` (`12.5×` indexing token amplification + `480,000`-token global `Map-Reduce` across all `1,200` Leiden communities per query, taking `18.5s` and burning `80× H200` = `$5.76M`) vs. a second-generation `LazyGraphRAG + LightRAG` Hybrid Architecture (`4× L40S` noun-phrase co-occurrence & `14B-FP8` incremental dual-level entity/edge indexing + `16× H200` `Top-8` vector-pruned community synthesis = `6,400` tokens/query)**, cutting query tokens by **`-98.7%`**, accelerating `P99` latency **`14.8×` (`18.5s → 1.25s`)**, and reducing 3-year GPU TCO to **`$1.25M` (saving `$4.51M / -78.3%`)**.
> - **中文伴侣版本 (Chinese Companion)**: [企业级知识图谱增强检索（GraphRAG vs. LazyGraphRAG vs. LightRAG）选型指南](./enterprise-graphrag-lazygraphrag-lightrag-vs-global-map-reduce-tco-sizer-faq.md)
> - **Interactive H5 Learning Lab (`#496`)**: [graphrag-lazygraphrag-lightrag-vs-global-mapreduce-lab.html](../h5/graphrag-lazygraphrag-lightrag-vs-global-mapreduce-lab.html)
> - **Standalone HTML Sizer**: [enterprise-graphrag-lazygraphrag-lightrag-vs-global-map-reduce-tco-sizer.html](../reports/enterprise-graphrag-lazygraphrag-lightrag-vs-global-map-reduce-tco-sizer.html)
> - **7-Card 4:5 Visual Deck**: [enterprise-graphrag-lazygraphrag-lightrag-vs-global-map-reduce-tco-sizer-cards.html](../reports/enterprise-graphrag-lazygraphrag-lightrag-vs-global-map-reduce-tco-sizer-cards.html)

![Enterprise GraphRAG Selection Summary](../../assets/svg/enterprise-graphrag-lazygraphrag-lightrag-vs-global-map-reduce-tco-sizer-faq-summary.svg)

---

## 1. Executive Summary (`50M` Indexed Tokens/Day + `120 QPS` Global & Multi-Hop Queries)

| Metric | ⛔ Anti-Pattern: V1 Full-LLM `GraphRAG` + `1,200`-Community `Map-Reduce` | ☁️ Option A: Standard Vector RAG (`#858`, No Graph) | ✅ Option B (Recommended): `LazyGraphRAG + LightRAG` (`4×L40S Indexing + 16×H200 Top-8 Synthesis`) | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Graph Indexing Token Multiplier** | `12.5×` corpus tokens | `0.0×` (Embeddings only) | **`0.8×` (Noun-phrase co-occurrence + `14B-FP8` entity/edge extraction)** | **`-92.0%` indexing cost** |
| **Query Prompt Tokens / Request** | `480,000 tokens` (Scans all `1,200` community reports) | `6,000 tokens` | **`6,400 tokens` (Dual-level vector pruning to `Top-8` sub-communities)** | **`-98.7%` query tokens (`75×`)** |
| **Incremental Document Updates** | ⛔ Requires full Leiden re-clustering | ✅ Instant | **✅ Instant incremental entity/edge append (`LightRAG`)** | **Zero re-indexing downtime** |
| **Global Synthesis Win-Rate & `P99`** | `93.0%` win-rate / `18.5 s` | `42.0%` (Fails global thematic queries) | **`92.4%` win-rate / `1.25 s` (`14.8×` faster)** | **Interactive global reasoning** |
| **GPU Fleet & 3-Year TCO** | `80× H200` (**`$5.76M`**) | `20 GPUs` (`$1.25M`, local facts only) | **`16× H200 + 4× L40S = 20 GPUs` (`$1.25M`)** | **Saves `$4.51M` (`-78.3%`)** |

---

## 2. Production Landing Checklist

- [ ] **Query-Type Routing**: Route `85%` specific single-hop fact lookups to standard Hybrid RAG (`#858`) and reserve GraphRAG strictly for multi-hop relationship traversal and cross-corpus thematic synthesis;
- [ ] **Replace Full `Map-Reduce` with `LazyGraphRAG / LightRAG` Sub-Graph Pruning**: Retrieve only the `Top-8` relevant community/entity sub-graphs (`6,400` tokens) rather than scanning all `1,200` communities (`480,000` tokens);
- [ ] **Offload Incremental Entity/Edge Extraction to `4× L40S`**: Use `Qwen2.5-14B-FP8` with `XGrammar` (`#877`) on `L40S` GPUs for background graph ingestion.
