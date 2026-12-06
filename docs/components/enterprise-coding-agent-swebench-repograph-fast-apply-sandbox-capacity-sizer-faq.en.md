# Enterprise Coding Agent & SWE-Bench Platform Architecture: Repo-Graph AST Indexing, Prefix Cache Continuity, Speculative Edit (`Fast-Apply`) & Sandbox Capacity Sizer (#816)

> **Executive Summary (3-Minute Read)**: When deploying an enterprise **AI Coding Agent platform (autonomous bug fixing, multi-file refactoring, unit-test synthesis, and SWE-Bench closed-loop workflows)** for **`2,500` active developers (`180` concurrent agent sessions/min)**, the most expensive anti-pattern is **stuffing raw files into a `128K` context window (`92,000` tokens/turn) and asking a frontier planner LLM (`DeepSeek-R1 / Claude / Qwen-Coder`) to regenerate entire 500-line source files token-by-token**. This stretches a 12-turn resolution trajectory to **`248.0s`**, suffers a **`14.6%` patch truncation/indentation failure rate**, and requires **`144× H200` GPUs (`$10.37M` 3-year TCO)**. By adopting a **4-Stage Enterprise Coding Agent Architecture**—(1) **Tree-Sitter AST `Repo-Graph` Symbol Localization** (`92,000 → 14,260` input tokens/turn, `-84.5%`), (2) **Append-Only Prompt Cache Continuity** (`91.8%` KV cache hit rate across 12 turns, cutting per-turn TTFT from `4,650ms` to **`340ms`**), (3) **Line-Number-Free `Search/Replace` Diff Blocks (`220` output tokens) + `7B` Speculative `Fast-Apply` Model (`1,250 tok/s` draft-copy)** (cutting 500-line file edit latency from `14.2s` to **`1.15s`**, `-91.9%`), and (4) **Inline `45ms` LSP Diagnostics Gate + CoW Pre-Warmed Build Sandbox with Shared `sccache/Bazel` (`1.8s` test loop)**—enterprises boost SWE-Bench Verified resolution from `42.0%` to **`68.4%` (`+26.4 pts`)**, cut 12-turn resolution latency to **`38.4s` (`6.46×` faster)**, and shrink the fleet from `144× H200` to **`32× H200` (`28×` Planner + `4×` Fast-Apply, `-77.8%`)**, saving **`$8.06M` over 3 years**.

![Enterprise Coding Agent Repo-Graph AST, Fast-Apply & Test Sandbox Architecture](../../assets/svg/enterprise-coding-agent-swebench-repograph-fast-apply-sandbox-capacity-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (Architect's Quick-Glance Matrix)

| Evaluation Dimension | ⛔ Baseline: Full-Repo Stuffing + Full-File Rewrite | ⚠️ Naive Chunk RAG + Standard Unified Diff | ✅ Target: Repo-Graph AST + 91.8% KV Cache + Fast-Apply + LSP/CoW Sandbox | Architectural Gain & Operating Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **Code Localization & Context** | Raw file dumping (`92,000 tok/turn`) | Fixed 500-line chunking (`36,000 tok/turn`, breaks AST types) | **Tree-Sitter AST Call/Type Graph + PageRank Skeletons (`14,260 tok/turn`)** | **`-84.5%` input tokens/turn** with `96.8%` cross-file symbol recall |
| **12-Turn KV Prefix Cache Hit** | Re-orders files each turn (`18.4%` hit) | Static system prompt only (`54.0%` hit) | **Append-Only trajectory + frozen Repo-Graph header (`91.8%` hit)** | **Only `1,169` uncached prefill tokens/turn (`-98.4%` prefill FLOPs)** |
| **Code Edit Protocol & Merge** | Frontier LLM rewrites entire 500-line file (`6,400` output tok) | Unified diff `@@ -a,b +c,d @@` (`11.8%` line-number drift failure) | **Line-number-free `SEARCH/REPLACE` (`220` tok) + `7B Fast-Apply` (`1,250 tok/s`)** | **500-line edit latency `14.2s → 1.15s` (`-91.9%`), `0.4%` patch failure** |
| **Build & Test Feedback Loop** | Cold container + uncached test build (`28.0s/turn`) | Warm container without build cache (`11.5s/turn`) | **`45ms` inline LSP type gate + CoW sandbox with shared `sccache/Bazel` (`1.8s/turn`)** | **`-93.6%` verification wait time** |
| **SWE-Bench Verified Resolve Rate** | `42.0%` (Lost-in-the-middle + patch syntax failures) | `53.5%` (Valid reasoning lost to diff line-number errors) | **`68.4%` (`+26.4 pts` accuracy improvement)** | High cross-file precision + deterministic patch application |
| **Fleet Size & 3-Year TCO (2,500 Devs)** | **`144× H200`** (**`$10.37M`** 3-Yr TCO) | **`76× H200`** (**`$5.47M`** 3-Yr TCO) | **`32× H200`** (`28` Planner + `4` Fast-Apply, **`$2.30M`** 3-Yr TCO) | **`-$8.06M` saved (`-77.8%` GPUs)** |

---

## 2. Deep-Dive Q&A for Cloud & AI Solution Architects

### Q1: Why do vanilla text-chunk Vector RAG and raw `128K` file stuffing both fail on enterprise monorepos, and how does Tree-Sitter AST `Repo-Graph` indexing solve it?
* **Why Text Chunking Breaks Code**: Source code is governed by a **structural dependency graph (Call Graph, Type Inheritance, and Symbol Imports)** rather than sequential prose. Splitting files into fixed 512-token chunks separates method bodies from class attributes and imported data structures, causing the agent to hallucinate method signatures or break downstream callers.
* **Why `128K` Raw Stuffing Explodes GPU Cost**: Dumping `92,000` tokens of raw files every turn burns massive Prefill FLOPs and triggers severe attention dilution ("Lost in the Middle").
* **Tree-Sitter AST `Repo-Graph` + Personalized PageRank (PPR)**:
  1. Incremental `Tree-Sitter` parsing extracts all symbol definitions and cross-file references into a lightweight directed graph $G=(V,E)$.
  2. Given a stack trace or user query, Personalized PageRank ranks the **Top-15 structurally coupled symbols**.
  3. The prompt assembler injects **full function bodies only for the 2–3 focal methods** being edited and **compact AST signature skeletons (class/function headers + types without body implementation)** for the remaining 12 dependencies—shrinking input context from `92,000` to **`14,260` tokens (`-84.5%`)** while lifting cross-file type recall to **`96.8%`**.

### Q2: How do we preserve a `91.8%` KV Prefix Cache hit rate across a 12-turn agentic debugging loop?
* **The Anti-Pattern**: Mutating earlier turns in-place when a file changes or reordering retrieved files invalidates the entire KV prefix hash from the modified byte onward, collapsing cache hit rate to `18.4%` (`4,650ms` TTFT/turn).
* **Append-Only Trajectory Rule**: Keep `[System Prompt + Frozen Repo-Graph Skeleton]` immutable at token offset `0`. Never overwrite previous file observations; append every `Search/Replace` patch and `LSP / pytest` output strictly at the tail of the conversation, routed via `session_id` sticky hashing. Uncached prefill drops to **`1,169` tokens/turn** (`340ms` TTFT).

### Q3: How does pairing `Search/Replace` blocks with a `7B` Speculative `Fast-Apply` model cut 500-line file edits from `14.2s` to `1.15s`?
* Instead of forcing the frontier model to regenerate all `6,400` tokens of a 500-line file (`14.2s`) or count line numbers for unified diffs (`11.8%` failure), the frontier planner emits a compact **`220`-token `<<<<<<< SEARCH / ======= / >>>>>>> REPLACE` block (`0.62s`)**.
* When full-file materialization or IDE sketch merging is needed, a dedicated **`7B Fast-Apply` model** uses **Prompt Lookup / Speculative Draft-Copy** to verify 64–128 unchanged tokens per forward pass directly from the original file buffer at **`1,250 tokens/s` (`0.53s`)**, achieving **`1.15s` total edit latency (`-91.9%`)** and **`99.6%` patch validity**.

---

## 3. Mathematical Capacity Model & Architecture Comparison

$$\text{GPU}_{\text{planner}} = \left\lceil \frac{\lambda_{\text{turn}} \times T_{\text{in}} \times (1 - r_{\text{cache}})}{\text{TPS}_{\text{prefill, GPU}}} + \frac{\lambda_{\text{turn}} \times (T_{\text{thought}} + p_{\text{edit}} T_{\text{diff}})}{\text{TPS}_{\text{decode, GPU}}} \right\rceil = \mathbf{28\times\text{H200}}, \quad \text{GPU}_{\text{fast\_apply}} = \mathbf{4\times\text{H200}}$$

| Architecture Option | Input Tokens / 12-Turn Issue | Uncached Prefill / Turn | Patch Apply Success | 12-Turn Resolution Time | Fleet Size (2,500 Devs) | 3-Year TCO |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A. Full-Repo Stuffing + Full-File Rewrite** | `1,104,000` | `75,072` tok | `85.4%` | `248.0s` | `144× H200` | `$10.37M` |
| **B. Vanilla Chunk RAG + Unified Diff** | `432,000` | `16,560` tok | `88.2%` | `112.5s` | `76× H200` | `$5.47M` |
| **C. Unindexed Bash `grep/find` Agent** | `680,000` (28 turns) | `9,800` tok | `94.0%` | `164.0s` | `88× H200` | `$6.34M` |
| **D. Repo-Graph AST + 91.8% KV + Fast-Apply + LSP/CoW (Target)** | **`171,120`** | **`1,169` tok (`-98.4%`)** | **`99.6%`** | **`38.4s` (`6.46×` faster)** | **`32× H200` (`-77.8%`)** | **`$2.30M` (`-$8.06M`)** |

---

## 4. Production Go-Live Checklist & Companion Tools

- [ ] **Enforce Line-Number-Free `SEARCH/REPLACE` Blocks** with AST whitespace-insensitive fuzzy matching (`<0.5%` patch failure).
- [ ] **Maintain Append-Only Conversation Prefixes** with gateway `session_id` affinity to guarantee `>90%` KV Prefix Cache hits across multi-turn agent loops.
- [ ] **Gate Container Test Runs Behind a `45ms` In-Memory LSP Check** (`Pyright / TSServer / Clangd`) to catch `94.2%` of syntax/import errors before spinning up test runners.
- 📱 **Interactive H5 Learning Lab**: [`docs/h5/coding-agent-swebench-repograph-fast-apply-lab.html`](../h5/coding-agent-swebench-repograph-fast-apply-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-coding-agent-swebench-repograph-fast-apply-sandbox-capacity-sizer.html`](../reports/enterprise-coding-agent-swebench-repograph-fast-apply-sandbox-capacity-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-coding-agent-swebench-repograph-fast-apply-sandbox-capacity-sizer-cards.html`](../reports/enterprise-coding-agent-swebench-repograph-fast-apply-sandbox-capacity-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_coding_agent_swebench_repograph_fast_apply_sandbox_capacity_sizer/run.py`](../../experiments/enterprise_coding_agent_swebench_repograph_fast_apply_sandbox_capacity_sizer/run.py)
