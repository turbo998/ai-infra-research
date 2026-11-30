# Enterprise Multi-Turn Agent & Deep-Research 3-Tier KV Cache Lifecycle (`HBM3e ↔ L2 Host Pinned DDR5 ↔ L3 RDMA/3FS`), Re-Prefill Elimination & GPU Sizer (`#669`)

> **Reader's Guide (3 Minutes for Key Takeaways, 10 Minutes for Active vs. Paused Session KV Math)**
> - **Interactive H5 Study Lab**: [Open `multiturn-agent-kv-cache-3tier-offload-sizer-lab.html`](../h5/multiturn-agent-kv-cache-3tier-offload-sizer-lab.html)
> - **Interactive HTML Sizer**: [Open `enterprise-multiturn-agent-kv-cache-3tier-offload-sizer.html`](../reports/enterprise-multiturn-agent-kv-cache-3tier-offload-sizer.html)
> - **7-Card 4:5 Visual Deck**: [Open `enterprise-multiturn-agent-kv-cache-3tier-offload-sizer-cards.html`](../reports/enterprise-multiturn-agent-kv-cache-3tier-offload-sizer-cards.html)
> - **中文版本**: [阅读中文版指南 (`#669`)](./enterprise-multiturn-agent-kv-cache-3tier-offload-sizer-faq.md)

![Multi-Turn Agent 3-Tier KV Cache Lifecycle Sizer Summary](../../assets/svg/enterprise-multiturn-agent-kv-cache-3tier-offload-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Overview)

When sizing GPU clusters for **multi-turn Agentic RAG, SQL/API tool-calling assistants, and Deep Research workflows** (`10–15` turns per task, context growing to `32K–96K` tokens, with `15–30 seconds` of external tool execution or user think-time between turns), Solution Architects face a massive memory-vs-compute trap. Across `800` concurrent active sessions (`40 QPS` turn arrival rate on a `70B Dense GQA` model), total in-flight KV state reaches **`7.81 TB` in `BF16`** (or **`3.91 TB` in `FP8 KV8`**):

1. **Why HBM-Only Multi-Turn Serving Fails Either on Latency (`2,840 ms TTFT`) or Cost (`40× H200`)**:
   - **Trap A (HBM-Only LRU Eviction + Full `32K` Re-Prefill Every Turn)**: During a `20-second` external SQL/browser tool call, `81.5%` of paused session KV blocks are evicted from `HBM3e`. When the tool response returns, the engine must re-prefill the entire `32K` prefix from scratch — wasting **`74.2%` of cluster Tensor Core FLOPs on redundant prefill**, spiking **`P95 TTFT` to `2,840 ms`**, degrading `P99 TPOT` to `38.6 ms` (`Goodput = 62.4%`), and requiring **`32× H200` (`$102,400/mo`)**.
   - **Trap B (Pinning All Paused Sessions in `HBM3e`)**: Hoarding `3.91 TB` of idle `FP8` KV cache inside `$32,000` `H200` GPUs while waiting for external APIs requires **`40× H200` (`$128,000/mo`)** at `<18%` average compute utilization.
2. **The Architecture Fix: Deploy a 3-Tier KV Lifecycle (`FP8 KV8 + L1 HBM Working Set <=1.5s + L2 Host Pinned DDR5 216 GB/s + L3 LMCache/Mooncake RDMA Pool`), Slashing `P95 TTFT` by `15.78×` (`2,840 → 180 ms`) and Cutting Fleet Size from `32× H200` to `12× H200` (`-62.5%` GPUs, Saving `$768,000/yr`)!**
   - By applying Little's Law separately to **actively computing turns** ($B_{\text{compute}} = 40 \times 1.2\text{ s} = 48$ sessions = `240 GB` HBM) versus **paused tool-waiting sessions** ($B_{\text{paused}} = 40 \times 18.8\text{ s} = 752$ sessions = `3.76 TB` offloaded to `$6/GB` Host DDR5 and RDMA DRAM), layer-pipelined DMA restores `5.0 GB` of historical KV in `23.1 ms` pure transfer (`118 ms` P95 with queueing) and prefills only the `1,280-token` new turn delta (`62 ms`).

---

## 2. Quantitative Architecture Decision Matrix (`800` Active `32K` Agent Sessions @ `40 QPS`)

| Architecture Strategy | KV Precision & Size / `32K` Session | Historical KV Hit Rate (`HBM + L2/L3`) | Redundant Re-Prefill FLOP Share | `P95 TTFT` | `P99 TPOT` | Dual-SLA `Goodput` | Required `H200` GPUs & Monthly Cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **1. HBM-Only LRU + Full Re-Prefill** | `BF16` (`10.0 GB`) | `18.5% + 0.0%` | `74.2%` | `2,840 ms` | `38.6 ms` | `62.4%` | `32× H200` (`$102,400/mo`) |
| **2. Pin All Paused Sessions in HBM3e** | `FP8` (`5.0 GB`) | `98.0% + 0.0%` | `4.5%` | `145 ms` | `11.8 ms` | `99.6%` | `40× H200` (`$128,000/mo`) |
| **3. 3-Tier KV Offload (`FP8 + L2 DDR5 + L3 RDMA`)** | **`FP8 KV8` (`5.0 GB`)** | **`34.0% + 62.5% = 96.5%`** | **`6.2%`** | **`180 ms` (`15.78×` faster)** | **`12.4 ms`** | **`99.4%`** | **`12× H200` (`$38,400/mo` · `-62.5%`)** |

---

## 3. Pre-Production Checklist

- [ ] **Enable `FP8 E4M3` KV Cache Quantization (`160 KB/tok` on `70B GQA`)**: Halves per-session `32K` KV footprint from `10.0 GB` to `5.0 GB` and doubles PCIe/RDMA restore speed.
- [ ] **Allocate `1.2–1.5 TB` of Host `Pinned HugePages DDR5` per 8-GPU Node for `L2 KV Offload`**: Ensure all 24 DDR5 channels and 4 `PCIe Gen5` switches (`216 GB/s` bidirectional) are active.
- [ ] **Trigger Immediate Async Offload on `<tool_call>` Emission**: Swap KV blocks out of `HBM3e` as soon as the model yields for an external tool/user wait rather than waiting for passive LRU pressure.
- [ ] **Enable `Envoy GIE` Prefix/Session Affinity Routing with `L3 RDMA` Fallback**: Route follow-up turns to the node holding the session's `L2 DDR5` blocks first, falling back to `47.8 GB/s` cross-node `LMCache/Mooncake RDMA` fetch when busy.
