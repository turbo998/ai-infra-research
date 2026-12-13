# Experiment `#971`: Enterprise Agent Memory Store (`Zep Temporal KG` vs. `Mem0` vs. `Cosmos DB`) & `K=10` Epoch Compaction Sizer

Reproducible analytical model for `#971` (`#586` H5 Lab): evaluates replacing 50-turn raw history replay (`42,000` tokens, `48× H200`) and cache-destroying per-turn `messages[-10:]` sliding windows (`0%` prefix cache hit) with `K=10` Epoch-Aligned Rolling Compaction (`3,600` active tokens, `-91.4%`, preserving `89.5%` Radix cache hits) and `Zep / Mem0` bi-temporal fact graphs (`94.8%` temporal recall), shrinking the fleet to `16× H200 ($1.15M, saving -$2.31M / -66.7%)`.

```powershell
python experiments\enterprise_agent_memory_zep_mem0_rolling_summary_971\run.py
python -m unittest tests\test_enterprise_agent_memory_zep_mem0_rolling_summary_971.py
```
