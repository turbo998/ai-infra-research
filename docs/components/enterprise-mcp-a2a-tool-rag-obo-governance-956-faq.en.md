# Enterprise Multi-Agent Protocols (**`Anthropic MCP` vs. `Google A2A` vs. `LangGraph / Semantic Kernel`**), Dynamic `Tool RAG` & `OBO` Security Sizer (`#956`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-mcp-a2a-tool-rag-obo-governance-956-faq.md`)](enterprise-mcp-a2a-tool-rag-obo-governance-956-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#571`)**: **[Open 120-Tool Schema Bloat Calculator, MCP vs. A2A vs. LangGraph Matrix & OBO Scope Intersection H5 Lab](../h5/mcp-a2a-tool-rag-obo-governance-956-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-mcp-a2a-tool-rag-obo-governance-956-sizer.html](../reports/enterprise-mcp-a2a-tool-rag-obo-governance-956-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-mcp-a2a-tool-rag-obo-governance-956-cards.html](../reports/enterprise-mcp-a2a-tool-rag-obo-governance-956-cards.html)**
> 🔗 **Related Deep Dives**: [AI Gateway Selection (`#937`)](enterprise-ai-gateway-five-stack-gie-kv-router-937-faq.en.md) · [Prefix Caching & 4-Stage Prompt (`#942`)](enterprise-prefix-caching-radix-cacheblend-template-942-faq.en.md)

![Enterprise Agent Protocols & Dynamic Tool RAG Summary](../../assets/svg/enterprise-mcp-a2a-tool-rag-obo-governance-956-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Stuffing `120` MCP Tool Schemas into Every Prompt Burns `48× H200 ($3.46M)` and Drops Accuracy to `68.5%`**:
   - Injecting `120` enterprise JSON tool schemas (`~200` tokens each = **`24,000` tokens/turn**) inflates P95 `TTFT` to `1,850 ms` and degrades tool-selection accuracy from `95.4%` to **`68.5%`** due to overlapping schema distraction. Worse, dynamically filtering the tool list at the beginning of the system prompt per user RBAC role mutates the prefix hash (`0%` Radix cache hit).
2. **Two-Tier Tool Injection (`4 Pinned Core Tools + Tail-Appended Top-8 Semantic Tool RAG`) + `OBO (User ∩ Agent)`**:
   - Pinning `4` universal tools in Block 0 (`100%` prefix cached) and appending only the **`Top-8` RBAC-filtered tools retrieved in `4 ms` via gateway vector search** at the prompt tail cuts uncached schema tokens by **`92.5%` (`24,000 → 1,800` tokens)**, restores tool accuracy to **`95.4%`**, slashes P95 `TTFT` to **`240 ms`**, and shrinks the fleet from `48× H200 ($3.46M)` to **`16× H200 ($1.15M, saving -$2.31M / -66.7%)`**.

| Protocol / Framework | Architectural Layer | Transport & State Model | Best Enterprise Fit |
| :--- | :--- | :--- | :--- |
| **`Anthropic MCP (Streamable HTTP)`** | **North-South (`Agent ↔ Tool / Data`)** | Stateless/Session `Streamable HTTP` JSON-RPC | **Universal standard for internal APIs, DBs, and SaaS tools** |
| **`Google A2A (Agent2Agent)`** | **East-West (`Agent ↔ Peer Autonomous Agent`)** | `Agent Card` discovery + async `Task / Artifact` streaming | **Cross-org / multi-vendor black-box agent delegation** |
| **`LangGraph`** | **Intra-Agent Cyclic State Machine** | Durable graph checkpoints + Human-in-the-Loop (`HITL`) | Complex cyclic agent state machines & deterministic recovery |
| **`Microsoft Agent Framework (SK + AutoGen)`** | **Enterprise .NET/Python Agent Runtime** | Native Entra ID `OBO`, Foundry integration & OTel GenAI | Regulated enterprise .NET/Python production platforms |

---

## ✅ 2. Pre-Production Checklist

- [ ] Standardize MCP servers on **`Streamable HTTP`** (retiring legacy sticky dual-endpoint `HTTP+SSE`) behind your enterprise AI Gateway;
- [ ] Cap per-turn exposed tools at **`≤ 12` (`4` pinned core + `Top-8` semantic `Tool RAG` appended after the cached prefix)** and enforce **`Effective_Scope = Scope(User) ∩ Scope(Agent)`** via `OAuth 2.0 On-Behalf-Of (OBO)`.
