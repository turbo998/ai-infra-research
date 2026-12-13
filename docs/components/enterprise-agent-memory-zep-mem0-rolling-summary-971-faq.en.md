# Enterprise Agent Long/Short-Term Memory & Session State Store (**`Zep Temporal KG` vs. `Mem0` vs. `LangGraph Postgres+Redis` vs. `Cosmos DB`**) Sizer (`#971`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-agent-memory-zep-mem0-rolling-summary-971-faq.md`)](enterprise-agent-memory-zep-mem0-rolling-summary-971-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#586`)**: **[Open 50-Turn Epoch-Compacted Memory Calculator, Zep vs. Mem0 vs. Cosmos Matrix & Prefix-Cache Preservation H5 Lab](../h5/agent-memory-zep-mem0-rolling-summary-971-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-agent-memory-zep-mem0-rolling-summary-971-sizer.html](../reports/enterprise-agent-memory-zep-mem0-rolling-summary-971-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-agent-memory-zep-mem0-rolling-summary-971-cards.html](../reports/enterprise-agent-memory-zep-mem0-rolling-summary-971-cards.html)**
> 🔗 **Related Deep Dives**: [Prefix Caching & 4-Stage Prompt (`#942`)](enterprise-prefix-caching-radix-cacheblend-template-942-faq.en.md) · [Multimodal Long-Context EPD (`#949`)](enterprise-long-context-multimodal-cluster-selection-949-faq.en.md)

![Enterprise Agent Memory & Rolling Summary Sizer Summary](../../assets/svg/enterprise-agent-memory-zep-mem0-rolling-summary-971-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why `messages[-10:]` Per-Turn Sliding Windows Destroy `Radix Prefix Cache` (`0%` Hit Rate) and Why Full History Burns `48× H200 ($3.46M)`**:
   - Dropping the oldest message on every turn (`pop(0)`) shifts the token offset of every remaining message — invalidating `100%` of the KV prefix cache on every turn (`8,500` tokens recomputed per turn!). Meanwhile, raw 50-turn history replay bloats context to `42,000` tokens.
2. **Epoch-Aligned Rolling Compaction ($K=10$ Turns) + Bi-Temporal Fact Graph (`Zep / Mem0`) (`48 → 16× H200`, Saving `-$2.31M / -66.7%`)**:
   - Keeping history strictly append-only across **$K=10$-turn epochs** (preserving `90%` Radix cache hits), compacting older turns + verbose tool JSONs asynchronously at epoch boundaries (`42,000 → 3,600` active tokens, `-91.4%`), and tracking time-bounded facts (`valid_from / invalid_at` in `Zep / Graphiti` or `Mem0`) lifts temporal memory accuracy from `52.0%` to **`94.8%`** while shrinking the fleet from `48× H200 ($3.46M)` to **`16× H200 ($1.15M, saving -$2.31M / -66.7%)`**.

| Memory / State Stack | Core Memory Abstraction | Temporal Fact Conflict Resolution | Best Enterprise Fit |
| :--- | :--- | :--- | :--- |
| **`Zep / Graphiti` (Bi-Temporal KG)** | **Episode → Entity → Bi-Temporal Fact Edge (`valid_from / invalid_at`)** | **⭐⭐⭐⭐⭐ Native temporal invalidation** | **Financial advisory, healthcare, and CRM long-horizon agents** |
| **`Mem0` (Hybrid Vector + Graph)** | **User / Session / Agent memory extraction (`ADD/UPDATE/DELETE`)** | **⭐⭐⭐⭐⭐ Automated LLM fact deduplication** | **Cross-session user personalization & preference memory** |
| **`LangGraph Postgres + Redis`** | **Short-term thread state checkpoints & time-travel replay** | ⭐⭐ (Requires upper-layer summarizer) | **Deterministic intra-session state recovery & HITL pause/resume** |
| **`Azure Cosmos DB (DiskANN)`** | **Global multi-region document state + native `DiskANN` vector index** | ⭐⭐⭐ (Storage foundation) | **Globally distributed enterprise agent state & vector store** |

---

## ✅ 2. Pre-Production Checklist

- [ ] Replace per-turn `messages[-N:]` slicing with **$K=10$-turn Epoch-Aligned Rolling Compaction** and dehydrate stale tool-call JSON payloads older than 2 turns into compact summary pointers.
