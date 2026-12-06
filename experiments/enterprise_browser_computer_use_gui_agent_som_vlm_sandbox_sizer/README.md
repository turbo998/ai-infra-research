# Experiment #821: Enterprise Browser-Use & Computer-Use GUI Agent Sizer

Reproduces the quantitative metrics for Guide `#821` (`enterprise-browser-computer-use-gui-agent-som-vlm-sandbox-sizer-faq.md`):
- **Hybrid `AXTree` (`72%` @ `480` tok) + `Set-of-Marks` (`28%` @ `780` tok)**: Cuts per-step tokens by **`-84.6%`** (`564` vs `3,640` tok) and lifts click accuracy from `71.6%` to **`99.1%`**.
- **Sliding-Window Image Eviction + `3.5`-Action Speculative Batching**: Shrinks cumulative workflow tokens from `342,000` to **`3,666` (`-98.9%`)**, speeds 18-step execution from `68.4s` to **`11.8s` (`5.80×`)**, lifts completion from `51.4%` to **`86.2%`**, and reduces fleet from `128× H200` (`$9.22M`) to **`24× H200` (`$1.73M`)**, saving **`$7.49M`** (`-81.2%`).
