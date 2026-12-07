# Experiment #849: Enterprise Speculative Decoding (`DeepSeek MTP` vs. `EAGLE-3` vs. `Prompt Lookup PLD` vs. `Draft-Target`) & Acceptance Alpha Sizer

Reproduces the quantitative metrics for Guide `#849` (`enterprise-speculative-decoding-mtp-eagle3-pld-acceptance-alpha-sizer-faq.md`):
- **Exact Expected Accepted Tokens Law ($\mathbb{E}[\tau] = (1 - \alpha^{K+1}) / (1 - \alpha)$)**: Compares `Prompt Lookup PLD` ($\alpha=0.84 \rightarrow 2.98\text{ tok/step}$, `0 GB` extra HBM for RAG/code edits), `DeepSeek Native MTP` ($\alpha=0.81 \rightarrow 2.75\text{ tok/step}$), `EAGLE-3` ($\alpha=0.78 \rightarrow 2.56\text{ tok/step}$), and legacy `7B Draft + 70B Target` (`1.45×` due to `14 GB` extra weight + KV sync overhead).
- **TPOT & Fleet Impact (`450 QPS` Interactive Pool)**: Accelerates `P99 TPOT` **`2.45×` (`14.2 → 5.8ms`, `172.4 tok/s/user`)** and shrinks the serving fleet from `64× H200` (`$4.61M`) to **`28× H200` (`$2.02M`, saving `$2.59M / -56.2%` over 3 years)**.
