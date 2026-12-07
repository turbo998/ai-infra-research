# Experiment #852: Enterprise Multi-Turn `MCP` Agent Tool-Wait `Little's Law` KV Inflation & Host Pinned DDR5 Swap Sizer

Reproduces the quantitative metrics for Guide `#852` (`enterprise-agentic-mcp-tool-wait-littles-law-ddr5-kv-swap-sizer-faq.md`):
- **`Little's Law` Tool-Wait KV Deflation (`250 Turn-QPS @ 24K`, `4.5s` External Tool Wait)**: Swapping KV blocks out to Host Pinned DDR5 in `5.2ms` over PCIe Gen5 upon `<EOS_TOOL>` shrinks HBM residence time from `6.10s` (`1.6s` GPU + `4.5s` I/O wait) to **`1.66s`**, cutting concurrent HBM KV slots by **`-72.8%` (`1,525 → 415` active sessions)**.
- **TTFT & Fleet Impact**: Combines sticky `Envoy GIE` routing and `50ms` pre-fetch back into HBM to accelerate per-turn `P99 TTFT` **`8.78×` (`1,580 → 180ms`)** and shrink the serving fleet from `72× H200` (`$5.18M`) to **`20× H200` (`$1.44M`, saving `$3.74M / -72.2%` over 3 years)**.
