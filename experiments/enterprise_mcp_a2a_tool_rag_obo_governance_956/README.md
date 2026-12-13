# Experiment `#956`: Enterprise Agent Protocols (`MCP` vs. `A2A` vs. `LangGraph/SK`), Dynamic `Tool RAG` & `OBO` Security Sizer

Reproducible analytical model for `#956` (`#571` H5 Lab): evaluates pinning `4` core tools in Block 0 (`100%` prefix cached) and dynamically injecting `Top-8` RBAC-filtered tools via `BGE-M3` gateway search, cutting uncached schema tokens `92.5%` (`24,000 → 1,800`), lifting tool accuracy `68.5% → 95.4%`, and shrinking fleet `48 → 16× H200` (`-$2.31M / -66.7%`).

```powershell
python experiments\enterprise_mcp_a2a_tool_rag_obo_governance_956\run.py
python -m unittest tests\test_enterprise_mcp_a2a_tool_rag_obo_governance_956.py
```
