# Enterprise Speculative Decoding Family Selection (`DeepSeek Native MTP` vs. `EAGLE-3` vs. `0GB Prompt Lookup PLD` vs. `Draft-Target`) & Acceptance $\alpha$ / $\mathbb{E}[\tau]$ Sizer (`#941`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-speculative-decoding-mtp-eagle3-pld-alpha-941-faq.md`)](enterprise-speculative-decoding-mtp-eagle3-pld-alpha-941-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#556`)**: **[Open Speculative Decoding Acceptance Alpha, E[τ], Little's Law KV Reduction & B=48 Cutoff H5 Lab](../h5/speculative-decoding-mtp-eagle3-pld-alpha-941-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-speculative-decoding-mtp-eagle3-pld-alpha-941-sizer.html](../reports/enterprise-speculative-decoding-mtp-eagle3-pld-alpha-941-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-speculative-decoding-mtp-eagle3-pld-alpha-941-cards.html](../reports/enterprise-speculative-decoding-mtp-eagle3-pld-alpha-941-cards.html)**
> 🔗 **Related H5 Academy**: [05 Parallelism & Acceleration](../h5-academy/05-parallelism-acceleration.html?lang=en)

![Enterprise Speculative Decoding Family & Acceptance Alpha Sizer Summary](../../assets/svg/enterprise-speculative-decoding-mtp-eagle3-pld-alpha-941-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Expected Accepted Tokens Formula ($\mathbb{E}[\tau] = \frac{1 - \alpha^{K+1}}{1 - \alpha}$)**:
   - Replacing legacy standalone `7B` draft models with **`0 GB` Prompt Lookup (`PLD N-gram`, $\alpha = 0.84 \implies 2.98\text{ tok/step}$)** for code/RAG, **`DeepSeek Native MTP` ($\alpha = 0.81 \implies 2.75\text{ tok/step}$)** for `<think>` reasoning, and **`EAGLE-3` ($\alpha = 0.78 \implies 2.62\text{ tok/step}$)** for general chat accelerates single-stream `TPOT` **`2.45×` (`14.2 → 5.8 ms`, `172.4 tok/s`)** with `100%` lossless output distribution.
2. **The Hidden `Little's Law` VRAM Dividend (`-59.1%` Active KV Footprint)**:
   - Because cutting `TPOT` by `2.45×` reduces request residency `E2EL` by `2.45×`, Little's Law ($B_{\text{active}} = \text{QPS} \times \text{E2EL}$) shrinks concurrent active HBM sequences from `3,280` to **`1,340` (`-59.1%`)** — compressing a `450 QPS` interactive fleet from `64× H200 ($4.61M)` to **`28× H200 ($2.02M, saving -$2.59M / -56.2%)`**.

| Speculative Mechanism | Extra Weight VRAM | Acceptance $\alpha$ ($K=3..4$) | Expected $\mathbb{E}[\tau]$ | Low-Batch `TPOT` | Primary Enterprise Fit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline Autoregressive** | `0 GB` | $K=0$ | `1.00 tok/step` | `14.2 ms` (`70.4 tok/s`) | High-batch `B > 48` compute-bound pools |
| **✅ `Prompt Lookup (PLD)`** | **`0.0 GB`** | **$\alpha = 0.84$** | **`2.98 tok/step`** | **`5.3 ms` (`188.7 tok/s`)** | **Code refactoring (`Fast-Apply`), RAG quotes, JSON edits** |
| **✅ `DeepSeek Native MTP`** | `+14 GB` | **$\alpha = 0.81$** | **`2.75 tok/step`** | **`5.8 ms` (`172.4 tok/s`)** | **`DeepSeek-V3/R1` `<think>` reasoning & coding** |
| **✅ `EAGLE-3` Feature Head** | **`+0.8–1.5 GB`** | **$\alpha = 0.78$** | **`2.62 tok/step`** | **`6.1 ms` (`163.9 tok/s`)** | **`Llama-3.3 / Qwen3` interactive chat & agents** |

---

## ✅ 2. Pre-Production Checklist

- [ ] Enable `0 GB` `Prompt Lookup Decoding` (`PLD`) on all SWE code-editing and RAG citation workloads;
- [ ] Enforce an automatic concurrency cutoff at `Batch = 36–48` so speculative verification never saturates Tensor Cores.
