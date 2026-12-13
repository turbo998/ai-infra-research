# Experiment `#923`: Enterprise Multi-Turn `MCP` Agent Tool-Wait `Little's Law` & `<EOS_TOOL>` DDR5 KV Swap Sizer (`#538` H5)

Reproducible analytical model showing how `4.5s` external API/database waits inflate active HBM slots under `Little's Law` from `400` to `1,525` (`73.8%` HBM idle waiting for HTTP), and how `<EOS_TOOL>` triggered `5.2ms` `PCIe Gen5` zero-copy swap to host pinned DDR5 cuts active HBM slots to `415` (`-72.8%`), accelerates resume `P99 TTFT` `8.78×` (`1,580 → 180ms`), and shrinks fleet `72 → 20× H200` (saving `$3.74M / -72.2%` at `250 Turn-QPS @ 24K`).

```bash
python experiments/enterprise_agent_mcp_tool_wait_littles_law_ddr5_kv_swap_923/run.py
```
