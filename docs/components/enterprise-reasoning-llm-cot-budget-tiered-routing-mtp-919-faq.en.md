# Enterprise Reasoning LLM (`DeepSeek-R1 / Qwen3 / o3-mini`) `<think>` Token Explosion, `65/25/10` Complexity Routing, Logit Soft-Closing & Native `MTP` Sizer Guide (`#919`)

> 🌐 **Language**: **[简体中文 (`enterprise-reasoning-llm-cot-budget-tiered-routing-mtp-919-faq.md`)](enterprise-reasoning-llm-cot-budget-tiered-routing-mtp-919-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#534`)**: **[Open Reasoning LLM `<think>` KV Explosion, 65/25/10 Router & Native MTP Sizer H5 Lab](../h5/reasoning-llm-cot-budget-mtp-919-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-reasoning-llm-cot-budget-tiered-routing-mtp-919-sizer.html](../reports/enterprise-reasoning-llm-cot-budget-tiered-routing-mtp-919-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-reasoning-llm-cot-budget-tiered-routing-mtp-919-cards.html](../reports/enterprise-reasoning-llm-cot-budget-tiered-routing-mtp-919-cards.html)**
> 🔗 **Related Deep Dives**: [TPM/TPS & Little's Law (`#915`)](enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-faq.en.md) · [Speculative Decoding (`#849`)](enterprise-speculative-decoding-mtp-eagle3-pld-acceptance-alpha-sizer-faq.en.md)

![Enterprise Reasoning LLM CoT Budget & Tiered Routing Sizer Summary](../../assets/svg/enterprise-reasoning-llm-cot-budget-tiered-routing-mtp-919-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **The Quadratic `Little's Law` Explosion of Unbounded `<think>` Models**:
   - Replacing a standard chat model (`350` output tokens, `E2EL = 3.8 s`) with an unbounded reasoning model (`2,800` average `<think> + answer` tokens, `E2EL = 30.4 s`) multiplies output volume by `8×` and inflates active HBM sequences ($B_{\text{active}} = \text{QPS} \times \text{E2EL}$) at `300 QPS` from `1,140` to **`9,120` concurrent sequences**!
2. **Three Architectural Controls (`128× H200 → 28× H200`, Saving `$7.20M / -78.1%`)**:
   - **`65 / 25 / 10` Complexity Routing (`/no_think` vs. `<think>`)**: Routes `65%` simple extraction/FAQ queries to `/no_think` (`280` tokens), `25%` medium queries to a `1K` thinking budget, and `10%` complex reasoning to a `4K` budget—cutting weighted output from `2,800` to **`635` tokens (`-77.3%`)**.
   - **Logit-Level `</think>` Soft-Closing**: Instead of hard `max_tokens` truncation (which leaves `18.5%` of responses cut off inside `<think>` with an empty final answer), dynamically boosts the `</think>` token logit at `85%` of the thinking budget (**`0.0%` empty answers, `94.8%` accuracy**).
   - **Native `MTP` Speculative Decoding (`TPOT: 11.2 ms → 5.8 ms`)**: Accelerates predictable reasoning monologue by **`1.92×`**, cutting weighted `E2EL` to **`3.9 s`** and active HBM slots to **`1,170` (`-87.2%`)**.

| Metric (`300 QPS` Enterprise Reasoning Service) | ⛔ 100% Unbounded `<think>` | ⚠️ Hard `max_tokens=1024` Cutoff | ✅ **`65/25/10 Router + Logit Soft-Closing + Native MTP`** | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Weighted Average Output Tokens** | `2,800 Tokens` | `980 Tokens` | **`635 Tokens` (`-77.3%`)** | **Eliminates overthinking** |
| **TPOT & Weighted `E2EL`** | `11.2 ms` / `30.4 s` | `11.2 ms` / `11.0 s` | **`5.8 ms` (`1.92×` MTP) / `3.9 s`** | **`7.79×` faster E2EL** |
| **Active HBM Concurrency (`B_active`)** | `9,120` sequences | `3,300` sequences | **`1,170` sequences (`-87.2%`)** | **Prevents HBM KV exhaustion** |
| **Empty Answer Rate & Accuracy** | `1.2%` / `94.2%` | **`18.5%` empty!** / `76.4%` | **`0.0%` empty / `94.8%` accuracy** | **Zero truncated answers** |
| **Required Fleet & 3-Year TCO** | `128× H200` (`$9.22M`) | `56× H200` (`$4.03M`) | **`28× H200` (`$2.02M`)** | **Saves `100 GPUs (-78.1%)` & `$7.20M`** |

---

## ✅ 2. Pre-Production Checklist

- [ ] **Route simple queries (`60%–70%`) to `/no_think` mode** at the AI Gateway;
- [ ] **Enforce Logit-level `</think>` Soft-Closing** instead of hard `max_tokens` truncation;
- [ ] **Enable native `MTP` or `EAGLE-3` speculative decoding** on all reasoning pools.
