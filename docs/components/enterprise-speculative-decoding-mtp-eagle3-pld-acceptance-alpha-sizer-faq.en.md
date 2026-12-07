# Enterprise Speculative Decoding Family Selection (`DeepSeek Native MTP` vs. `EAGLE-3` vs. `Prompt Lookup PLD` vs. `Standalone Draft-Target`) & Acceptance Rate $\alpha$ Sizer (#849)

> **Executive Summary (3-Minute Read)**: Serving **`450 QPS` of latency-critical interactive traffic (IDE code edits, real-time voice, and RAG summarization requiring `P99 TPOT <= 6.5ms` or `>150 tok/s/user`)** via standard 1-token autoregressive decoding (`14.2ms` TPOT = `70.4 tok/s`, requiring **`64× H200` GPUs = `$4.61M`**) or legacy standalone `7B Draft + 70B Target` models (`+14 GB` extra HBM, `3.8ms` serial 32-layer draft overhead, and only `1.45×` speedup) leaves up to `85%` of Tensor Core FLOPs idle during memory-bound Decode. By applying the **Expected Accepted Tokens Law ($\mathbb{E}[\tau] = \frac{1 - \alpha^{K+1}}{1 - \alpha}$)** and routing workloads across **Three Zero/Low-Overhead Speculative Engines**—(1) **Prompt Lookup Decoding (`PLD / N-gram`: `0 GB` extra HBM, `<0.05ms` draft time, $\alpha = 0.84 \Rightarrow 2.98\text{ tok/step}$, `2.65×` speedup for RAG/code-edit tasks)**, (2) **DeepSeek Native `MTP` (`0.40ms` 1-layer head, $\alpha = 0.81 \Rightarrow 2.75\text{ tok/step}$, `2.38×` speedup for `671B MoE`)**, and (3) **`EAGLE-3` Feature-Level Tree Head (`+2.4 GB` HBM, $\alpha = 0.78 \Rightarrow 2.56\text{ tok/step}$, `2.24×` speedup for Dense `70B/405B`)**—enterprises cut blended `P99 TPOT` **`2.45×` (`14.2 → 5.8 ms`, `172.4 tok/s/user`)**, compress `Little's Law` in-flight concurrency by **`-59.1%`**, and shrink the fleet from `64× H200` to **`28× H200` (`-56.2%`, saving `$2.59M` over 3 years)**.

![Enterprise Speculative Decoding MTP vs EAGLE-3 vs PLD vs Draft-Target Sizer](../../assets/svg/enterprise-speculative-decoding-mtp-eagle3-pld-acceptance-alpha-sizer-faq-summary.svg)

---

## 1. Executive Summary Card: 4-Engine Speculative Decoding Matrix (`450 QPS` Interactive Pool)

| Speculative Engine | Extra Weight HBM | Draft Latency ($K=3$) | Acceptance $\alpha$ & $\mathbb{E}[\tau]$ | Net Speedup ($B \le 24$) | Fleet & 3-Yr TCO (`450 QPS`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **⛔ Standard 1-Token AR (`K=0`)** | `0.0 GB` | `0.00 ms` | `1.00 tok/step` | `1.00×` (`14.2ms` TPOT) | **`64× H200` (`$4.61M`)** |
| **⚠️ Standalone `7B Draft + 70B`** | `+14.0 GB` + KV | `3.80 ms` (32 layers) | $\alpha = 0.68 \Rightarrow 2.15\text{ tok/step}$ | `1.45×` (`9.8ms` TPOT) | `48× H200` (`$3.46M`) |
| **📘 `EAGLE-3` Feature Head** | **`+2.4 GB`** | **`0.45 ms` (1 layer)** | **$\alpha = 0.78 \Rightarrow 2.56\text{ tok/step}$** | **`2.24×` (`6.3ms` TPOT)** | `32× H200` (`$2.30M`) |
| **✅ Routed `PLD (0GB) + MTP / EAGLE-3`** | **`0–2.4 GB` (`+14B` MTP)** | **`0.05–0.40 ms`** | **$\alpha = 0.81\text{–}0.84 \Rightarrow 2.82\text{ tok/step}$** | **`2.45×` (`5.8ms` TPOT)** | **`28× H200` (`$2.02M`, `-$2.59M`)** |

---

## 2. Companion Interactive Tools & Reproducible Model

- 📱 **464th Interactive H5 Learning Lab**: [`docs/h5/speculative-decoding-mtp-eagle3-pld-alpha-sizer-lab.html`](../h5/speculative-decoding-mtp-eagle3-pld-alpha-sizer-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-speculative-decoding-mtp-eagle3-pld-acceptance-alpha-sizer.html`](../reports/enterprise-speculative-decoding-mtp-eagle3-pld-acceptance-alpha-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-speculative-decoding-mtp-eagle3-pld-acceptance-alpha-sizer-cards.html`](../reports/enterprise-speculative-decoding-mtp-eagle3-pld-acceptance-alpha-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_speculative_decoding_mtp_eagle3_pld_acceptance_alpha_sizer/run.py`](../../experiments/enterprise_speculative_decoding_mtp_eagle3_pld_acceptance_alpha_sizer/run.py)
