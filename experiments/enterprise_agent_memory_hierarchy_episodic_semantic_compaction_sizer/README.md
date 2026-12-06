# Experiment #826: Enterprise Long-Horizon Agent Memory & Bi-Temporal KG Sizer

Reproduces the quantitative metrics for Guide `#826` (`enterprise-agent-memory-hierarchy-episodic-semantic-compaction-sizer-faq.md`):
- **3-Tier Cognitive Memory (`720` Procedural + `1,800` Working + `1,800` Bi-Temporal KG = `4,320` tokens)**: Compresses 90-day session memory context by **`-97.6%`** (`180,000 → 4,320` tok).
- **Bi-Temporal Edge Invalidation & Fleet (`600 QPS`)**: Cuts temporal contradiction rate to **`1.2%`**, lifts 90-day recall accuracy to **`94.4%` (`+32.9 pts`)**, cuts P95 TTFT from `4,200ms` to **`290ms` (`14.5×`)**, and shrinks fleet from `112× H200` (`$8.06M`) to **`20× H200` (`$1.44M`)**, saving **`$6.62M`**.
