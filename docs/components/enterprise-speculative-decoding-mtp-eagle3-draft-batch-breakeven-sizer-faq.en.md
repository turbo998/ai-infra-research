# Enterprise Speculative Decoding (`DeepSeek MTP` vs. `EAGLE-3` vs. `Standalone Draft-Target`) Selection & Batch Break-Even Capacity Sizing Guide (`B=1..64` Roofline Math)

> **Language / 语言**: [简体中文](./enterprise-speculative-decoding-mtp-eagle3-draft-batch-breakeven-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/speculative-decoding-mtp-eagle3-draft-batch-breakeven-lab.html) · [🧮 HTML Interactive Sizer](../reports/enterprise-speculative-decoding-mtp-eagle3-draft-batch-breakeven-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-speculative-decoding-mtp-eagle3-draft-batch-breakeven-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_speculative_decoding_mtp_eagle3_draft_batch_breakeven_sizer/README.md)

![Enterprise Speculative Decoding Selection & Batch Break-Even Summary](../../assets/svg/enterprise-speculative-decoding-mtp-eagle3-draft-batch-breakeven-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Read)

| Dimension | Option A: Standard Autoregressive Decoding (Forced to Cap `B=12` to Meet `P99 ITL ≤ 8.0ms`) | Option B: Legacy Standalone Draft Model (`7B Draft + 70B Target`) with Static `K=5` | Option C (Recommended): **`DeepSeek Native MTP` / `EAGLE-3` Feature Head + Dynamic Batch-Aware Gating (`K=3 @ B≤20`, `K=1 @ B≤36`, `K=0 @ B>36`)** |
| :--- | :--- | :--- | :--- |
| **Target Scenario** | Offline jobs insensitive to single-stream generation speed | Single-user local demos (collapses under high-concurrency traffic bursts) | **Real-time coding (`#758`), voice contact centers (`#757`), long `<think>` reasoning, and interactive agents (`400 QPS` · `P99 ITL ≤ 8.0ms` = `≥125 tok/s` per stream)** |
| **Accepted Tokens / Step ($\tau$) & Rate ($\alpha$)** | $\tau = 1.00$ tok/step | $\alpha = 0.68$ (`+14 GB` extra draft VRAM & separate KV cache) | **$\alpha = 0.82–0.86$ · Emits $\tau = 2.48$ accepted tokens/step at $K=3$ (100% lossless output distribution!)** |
| **Single-Stream `P99 ITL` Latency** | `7.8 ms` at `B=12` (degrades to `13.8 ms` at `B=20`, breaching SLA) | `7.1 ms` at low load; **degrades to `19.5 ms` (`0.84×` slowdown!) at `B=48` due to compute saturation** | **`6.2 ms` (`161.3 tok/s`, `2.21×` faster at `B=20`, with zero high-load degradation via auto-throttling)** |
| **SLA-Compliant Throughput / H200** | **`920 tok/s/GPU`** (starved by `B=12` cap) | `1,240 tok/s/GPU` | **`2,030 tok/s/GPU` (`2.21×` higher SLA-compliant throughput per GPU)** |
| **Fleet for `400 QPS` & 3-Year TCO** | **`64× H200`** · **`$5.04M` 3-Yr TCO** | `48× H200` · `$3.78M` 3-Yr TCO | **`32× H200` (`-50.0%` GPUs) · `$2.52M` 3-Yr TCO (`$2.52M / -50.0%` saved)** |

> **Architect's Takeaway**: Speculative Decoding is governed by the **Roofline Ridge-Point Law**:
> - At **low-to-medium batch sizes ($B \le 24$, memory-bandwidth-bound regime)**, H200 Tensor Cores sit `>75%` idle while waiting `12ms` for HBM weight reads. Verifying $K=3$ draft tokens per sequence ($20 \times 4 = 80$ tokens) adds only `+12%` step time while emitting **`2.48` accepted tokens/step ($\alpha = 0.82$)**—delivering a **`2.21×` speedup (`P99 ITL` cut from `13.8ms` to `6.2ms`)**!
> - Above the **critical batch threshold ($B > 36$, where $B(K+1)$ crosses the `~144`-token H200 arithmetic intensity ridge point)**, verification becomes **compute-bound**: rejected draft tokens consume saturated Tensor Core FLOPs and cause a **`0.84×` net slowdown** if $K=5$ is left static.
> By deploying **`DeepSeek Native MTP` or `EAGLE-3`** (`<2%` parameter overhead, reusing target hidden states) with **Dynamic Batch-Aware $K(B)$ Throttling** (`K=3` for $B \le 20$, `K=1` for $20 < B \le 36$, `K=0` for $B > 36$), enterprises meet a strict `P99 ITL ≤ 8.0ms` SLA at `400 QPS` using **`32× H200` instead of `64× H200` (`-50.0%` GPUs, saving `$2.52M` over 3 years)**.

---

## 2. Exact Speculative Speedup & Break-Even Batch Math

1. **Expected Accepted Tokens per Verification Step ($\tau$)**:
   $$\tau(\alpha, K) = \sum_{m=0}^{K} \alpha^m = \frac{1 - \alpha^{K+1}}{1 - \alpha} \quad \xrightarrow{\alpha=0.82,\ K=3,\ \text{with decay}} \quad \mathbf{2.48\text{ tokens/step}}$$
2. **Critical Batch Break-Even Formula ($B_{\text{crit}}$)**:
   $$S(B, K) = \frac{\tau(\alpha, K)}{\max\big(1 + 0.04K,\ B(K+1)/B_{\text{ridge}}\big) + c_{\text{draft}}} \ge 1.0 \implies B_{\text{crit}} \approx \frac{B_{\text{ridge}}(\tau - c_{\text{draft}})}{K + 1} \approx \mathbf{36}$$

---

## 3. Pre-Production Checklist

- [ ] Configure `speculative_disable_by_batch_size=36` in `vLLM / SGLang` so speculative heads automatically bypass during compute-bound traffic spikes.
- [ ] Prefer **Native MTP (`DeepSeek-V3/R1`)** or **EAGLE-3 feature heads** over standalone draft models to avoid dual-model KV fragmentation and extra VRAM overhead.
- [ ] Enable zero-VRAM **N-Gram Prompt Lookup** on code-editing (`Fast-Apply`) and extractive summarization routes (`>2.3×` speedup).
