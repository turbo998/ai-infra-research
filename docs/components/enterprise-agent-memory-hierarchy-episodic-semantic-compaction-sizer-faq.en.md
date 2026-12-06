# Enterprise Long-Horizon Agent Memory Architecture: 3-Tier Cognitive Memory (`Procedural / Working / Bi-Temporal KG`) & Nighttime Compaction Sizer (#826)

> **Executive Summary (3-Minute Read)**: Scaling **personalized enterprise AI Copilots and account-management agents (`600 QPS` across `50,000` active users over 90-day relationships)** fails when architects **append raw 90-day chat transcripts (`180,000` tokens/turn) into long-context windows**—incurring **`4,200ms` cold-session TTFT** and burning **`112× H200` GPUs (`$8.06M` 3-year TCO)**—or when they dump raw conversation chunks into **flat vector stores**, which retrieve outdated January facts alongside updated March decisions and trigger **`34.2%` temporal contradiction hallucinations (`61.5%` long-horizon accuracy)**. By architecting a **3-Tier Cognitive Memory Hierarchy (`Mem0 / Zep Bi-Temporal KG / Letta` pattern)**—(1) **Tier-1 Pinned Procedural/Persona Memory (`720` tokens at offset 0) + 6-Turn Sliding Working Memory (`1,800` tokens)**, (2) **Tier-2 Bi-Temporal Semantic Knowledge Graph (`1,800` tokens injected with `[t_valid_from, t_invalidated_at]` edge intervals resolving `98.8%` state-change conflicts)**, and (3) **Tier-3 Nighttime Tidal Episodic Compaction (`$0` off-peak GPUs distilling `180K` raw logs into compact graph triples, cutting injected memory tokens by `-97.6%` to `4,320` tokens)**—enterprises boost 90-day recall accuracy from `61.5%` to **`94.4%` (`+32.9 pts`)**, cut P95 TTFT **`14.5×` (`4,200ms → 290ms`)**, and shrink the fleet from `112× H200` to **`20× H200` (`-82.1%`)**, saving **`$6.62M` over 3 years**.

![Enterprise 3-Tier Agent Memory & Bi-Temporal Knowledge Graph Architecture](../../assets/svg/enterprise-agent-memory-hierarchy-episodic-semantic-compaction-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (Architect's Quick-Glance Matrix)

| Dimension | ⛔ 90-Day Raw Transcript Stuffing (`180K` tok) | ⚠️ Flat Vector Chunk RAG (`18K` tok) | ✅ 3-Tier Cognitive Memory + Bi-Temporal KG + Nightly Compaction (Target) | Architectural Gain & Operating Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **Memory Tokens Injected / Turn** | `180,000 tok` (`94%` obsolete chatter/drafts) | `18,000 tok` (Top-30 raw dialogue chunks) | **`4,320 tok` (`720` Procedural + `1,800` Working + `1,800` Bi-Temporal KG, `-97.6%`)** | Bounded $O(1)$ prompt size across multi-month usage |
| **Temporal Contradiction Rate** | `28.5%` (Lost-in-the-middle confusion) | `34.2%` (retrieves old + new values together) | **`1.2%` (`[t_valid_from, t_invalidated_at]` closes superseded edges)** | **`98.8%` conflict resolution** on evolving facts |
| **90-Day Recall Accuracy** | `64.0%` | `61.5%` | **`94.4%` (`+32.9 pts` on LongMemEval / LoCoMo)** | High precision across multi-session state changes |
| **Session-Start P95 TTFT** | `4,200 ms` (recomputes `180K` prefill) | `680 ms` | **`290 ms` (`14.5×` faster session startup)** | Sub-300ms interactive responsiveness |
| **Memory Compaction Cost** | `$0` offline (paid on every online turn) | Inline LLM extraction (`+380ms` latency) | **`$0` extra GPU CapEx (nighttime `00:00–06:00` tidal consolidation)** | Zero daytime extraction bottleneck |
| **Fleet Size & 3-Yr TCO (`600 QPS`)** | **`112× H200`** (**`$8.06M`** 3-Yr TCO) | `42× H200` (`$3.02M` 3-Yr TCO) | **`20× H200` (`$1.44M` 3-Yr TCO)** | **`-$6.62M` net savings (`-82.1%` GPUs)** |

---

## 2. Deep-Dive Q&A for Cloud & AI Solution Architects

### Q1: Why does Flat Vector RAG fail when user/project facts evolve over time, and how do Bi-Temporal Knowledge Graph edges (`[t_valid_from, t_invalidated_at]`) solve it?
* Standard vector search ranks chunks purely by semantic similarity: if a project's budget changed in March from `$200K` (January) to `$120K` (March), both chunks match "What is the project budget?" with `>0.90` cosine similarity, causing the LLM to hallucinate or hedge (`34.2%` contradiction rate).
* A **Bi-Temporal Knowledge Graph** attaches `[t_valid_from, t_invalidated_at]` to every relational edge. When the March update arrives, an async resolver sets `t_invalidated_at = '2026-03-04'` on the January edge so default queries retrieve **only currently active facts (`t_invalidated_at IS NULL`)** while preserving full historical lineage for audit queries.

---

## 3. Mathematical Capacity Model & Architecture Comparison

$$T_{\text{Memory}} = T_{\text{Procedural}}(720) + T_{\text{Working}}(1,800) + T_{\text{BiTemporal\_KG}}(1,800) = \mathbf{4,320\text{ tok}} \implies \mathbf{20\times\text{H200}} \quad (\text{vs. } 112\times\text{H200, }-82.1\%)$$

| Architecture Option | Injected Memory Tokens | Contradiction Rate | 90-Day Recall Accuracy | P95 TTFT | Fleet (`600 QPS`) | 3-Year TCO |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A. 90-Day Raw Transcript Dump** | `180,000` | `28.5%` | `64.0%` | `4,200 ms` | `112× H200` | `$8.06M` |
| **B. Last-10-Turns Sliding Window Only** | `3,200` | N/A | `21.0%` (amnesia) | `240 ms` | `16× H200` | Fails multi-session SLA |
| **C. Flat Vector Chunk RAG** | `18,000` | `34.2%` | `61.5%` | `680 ms` | `42× H200` | `$3.02M` |
| **D. 3-Tier Memory + Bi-Temporal KG (Target)** | **`4,320` (`-97.6%`)** | **`1.2%`** | **`94.4%` (`+32.9 pts`)** | **`290 ms` (`14.5×`)** | **`20× H200` (`-82.1%`)** | **`$1.44M` (`-$6.62M`)** |

---

## 4. Production Go-Live Checklist & Companion Tools

- [ ] **Bound Injected Session Memory to `<5,000` Tokens** (`720` Procedural + `1,800` Working + `1,800` Active Bi-Temporal KG) regardless of how many months a user has interacted with the agent.
- [ ] **Run Episodic Reflection & Graph Compaction on Nighttime Tidal GPUs (`00:00–06:00`)** rather than blocking daytime user turns.
- 📱 **Interactive H5 Learning Lab**: [`docs/h5/agent-memory-hierarchy-bitemporal-kg-lab.html`](../h5/agent-memory-hierarchy-bitemporal-kg-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-agent-memory-hierarchy-episodic-semantic-compaction-sizer.html`](../reports/enterprise-agent-memory-hierarchy-episodic-semantic-compaction-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-agent-memory-hierarchy-episodic-semantic-compaction-sizer-cards.html`](../reports/enterprise-agent-memory-hierarchy-episodic-semantic-compaction-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_agent_memory_hierarchy_episodic_semantic_compaction_sizer/run.py`](../../experiments/enterprise_agent_memory_hierarchy_episodic_semantic_compaction_sizer/run.py)
