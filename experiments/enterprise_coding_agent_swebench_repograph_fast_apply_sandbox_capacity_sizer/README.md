# Experiment #816: Enterprise Coding Agent & Fast-Apply Capacity Sizer

Reproduces the quantitative metrics for Guide `#816` (`enterprise-coding-agent-swebench-repograph-fast-apply-sandbox-capacity-sizer-faq.md`):
- **Tree-Sitter AST `Repo-Graph` Indexing**: `92,000 → 14,260` input tokens/turn (`-84.5%`)
- **Append-Only KV Prefix Cache**: `91.8%` hit rate (`75,072 → 1,169` uncached prefill tokens/turn, `-98.4%`)
- **`Search/Replace` (`220` tok) + `7B Fast-Apply` (`1,250 tok/s`)**: 500-line file edit latency `14.20s → 1.15s` (`-91.9%`), `0.4%` patch failure
- **Capacity & TCO (2,500 Devs)**: `144× H200` (`$10.37M`) → `32× H200` (`28×` Planner + `4×` Fast-Apply, `$2.30M`), saving **`$8.06M`** (`-77.8%`).
