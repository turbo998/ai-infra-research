# Enterprise Private Coding Copilot & Autonomous `SWE-Agent` Platform Selection & 3-Tier Fleet Sizer (`#959`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-coding-copilot-swe-agent-3tier-959-faq.md`)](enterprise-coding-copilot-swe-agent-3tier-959-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#574`)**: **[Open 5,000-Developer 3-Tier Fleet Calculator, 300ms Keystroke Debounce & FIM/Chat/SWE-Agent Matrix H5 Lab](../h5/coding-copilot-swe-agent-3tier-959-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-coding-copilot-swe-agent-3tier-959-sizer.html](../reports/enterprise-coding-copilot-swe-agent-3tier-959-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-coding-copilot-swe-agent-3tier-959-cards.html](../reports/enterprise-coding-copilot-swe-agent-3tier-959-cards.html)**
> 🔗 **Related Deep Dives**: [Speculative Decoding MTP/EAGLE-3/PLD (`#941`)](enterprise-speculative-decoding-mtp-eagle3-pld-alpha-941-faq.en.md) · [Open-Weight Model Families (`#932`)](enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-faq.en.md)

![Enterprise Coding Copilot & SWE Agent 3-Tier Sizer Summary](../../assets/svg/enterprise-coding-copilot-swe-agent-3tier-959-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Monolithic `70B/235B` Coding Pools Miss the `<150 ms` IDE `FIM` SLA (`420 ms` P95) and Burn `96× H200 ($6.91M)`**:
   - `82%` of enterprise coding requests are short `64`-token Fill-in-the-Middle (`FIM`) Tab completions. Without a **`300 ms` IDE keystroke debounce + `10 ms` cancel-on-type**, `72%` of in-flight generations are superseded by the next keystroke, and `70B+` models cannot meet the `<150 ms` developer flow budget.
2. **Three-Tier Heterogeneous Coding Architecture (`8× L40S + 16× H200 = $1.30M`, Saving `-$5.61M / -81.2%`)**:
   - **Tier-1 Keystroke `FIM` (`82%` QPS, `8× L40S`)**: Runs `Qwen2.5-Coder-7B/14B FP8` with **`0 GB` Prompt Lookup Decoding (`PLD`, $\alpha=0.84$)** and `300 ms` client debounce, achieving **`115 ms` P95 `FIM` latency (`3.65×` faster)**;
   - **Tier-2 Repo Chat & Refactoring (`14%` QPS, `8× H200`)**: Uses **`Tree-sitter AST Repo-Map`** symbol skeletons pinned in Block 0 (**`91%` Radix prefix cache hit**);
   - **Tier-3 Autonomous `SWE-Agent` (`4%` QPS, `8× H200`)**: Runs `DeepSeek-V3/R1` or `Qwen3-235B` paired with **`Firecracker MicroVM` CI test sandboxes**.

| Workload Tier (`5,000` Developers) | QPS Share | Target SLA | Optimal Model & Acceleration | GPU Allocation |
| :--- | :--- | :--- | :--- | :--- |
| **Tier-1: IDE `Tab` Autocomplete (`FIM`)** | **`82%`** | **`< 150 ms` E2EL** | **`7B/14B FP8 + 0GB PLD` ($\alpha=0.84$, `115 ms` P95)** | **`8× L40S`** |
| **Tier-2: Multi-File Repo Chat** | `14%` | `< 500 ms` TTFT | **`Tree-sitter AST Repo-Map` + `32B/70B` (`91%` cache hit)** | **`8× H200`** |
| **Tier-3: Autonomous `SWE-Agent` PRs** | `4%` | Async minutes | **`235B/671B MoE` + `Firecracker` CI test runner** | **`8× H200`** |

---

## ✅ 2. Pre-Production Checklist

- [ ] Isolate the **`Tier-1 L40S FIM` pool** physically from long-context `Chat/Agent` prefills, enforce **`300 ms` IDE keystroke debounce + `Cancel-on-Type`**, and enable **`0 GB PLD` speculative decoding**.
