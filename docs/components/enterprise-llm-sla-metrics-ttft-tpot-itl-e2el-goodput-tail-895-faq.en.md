# Enterprise LLM Core Evaluation Metrics (`TTFT / TPOT / ITL / E2EL / Goodput / $/1M Effective Tokens`), `P50/P90/P99` Tail-Jitter RCA & Streaming Pacing Guide (`#895`)

> 🌐 **Language**: **[简体中文 (`enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-895-faq.md`)](enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-895-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#510` Milestone)**: **[Open TTFT/TPOT/ITL/Goodput Waveform & Streaming Pacing H5 Lab](../h5/llm-sla-metrics-ttft-tpot-itl-goodput-895-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-895-sizer.html](../reports/enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-895-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-895-cards.html](../reports/enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-895-cards.html)**
> 🔗 **Related Deep Dives**: [PD Disaggregation (`#890`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq.en.md) · [3-Watermark GPU Sizer (`#893`)](enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-faq.en.md) · [Platform TCO & 5 Gateways (`#894`)](enterprise-ai-platform-paygo-ptu-k8s-gateway-breakthrough-radar-894-faq.en.md)

![Enterprise LLM SLA Metrics TTFT/TPOT/ITL/Goodput & P99 Tail Jitter Summary](../../assets/svg/enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-895-faq-summary.svg)

---

## 📌 Executive Summary (3-Minute Takeaways)

1. **Why Request-Mean `TPOT` Masks Severe `P99 ITL` Streaming Freezes**:
   - **$\text{TPOT} = \frac{\text{E2EL} - \text{TTFT}}{S_{\text{out}} - 1}$** averages all step intervals inside a request first, hiding a `480 ms` mid-stream freeze across `512` tokens (`<1 ms` impact on mean `TPOT`).
   - **$\text{ITL}_i = t_i - t_{i-1}$** measures the percentile across every individual token transition. Production SLAs must enforce **`Client-Perceived P99 ITL ≤ 18–25 ms`**.
2. **Eliminating the 4 Root Causes of P99 Tail Stalls**:
   - **Culprit ① (`+480 ms` freeze)**: Reverse-proxy `proxy_buffering 4KB` + `Gzip` trapping 48 tokens before flushing $\rightarrow$ Disable proxy buffering + enable **`25ms / 3-Token` adaptive SSE pacing**.
   - **Culprit ② (`+320 ms` spike)**: `98%` HBM KV saturation triggering request preemption & recomputation $\rightarrow$ Enforce **`85%` HBM admission gate**.
   - **Culprit ③ (`+42 ms` periodic stall)**: Colocated Chunked Prefill interleaving $\rightarrow$ Deploy **`#890` PD Disaggregation**.
   - **Culprit ④ (`+18 ms` jitter)**: Python GIL blocking main-thread detokenization $\rightarrow$ Use **zero-GIL multi-process detokenizers (`vLLM V1 / SGLang`)**.
3. **Production Impact (`500 QPS @ 8K/512`)**: Slashes client **`P99 ITL` from `84.0 ms` (`520 ms` buffered) to `13.4 ms` (`6.27×` faster)**, lifts dual-SLA **`Goodput` from `54.0%` to `99.6%`**, cuts effective token cost from `$0.068` to **`$0.024 / 1M` (`2.83×` cheaper)**, and shrinks the fleet from `80× H200` to **`32× H200` (`-60.0%` GPUs, saving `$3.46M` over 3 years)**.

| Core Metric (`500 QPS` · `8K In / 512 Out` · `SLA: TTFT ≤ 450ms, ITL ≤ 18ms`) | ⛔ Unoptimized Baseline (Colocated + `98%` HBM + `4KB` Proxy Buffer + GIL) | ⚠️ Engine-Only Tuning (Proxy Buffer Left On) | ✅ Full-Stack Remediation (`PD + 85% Gate + Zero-GIL + 25ms Pacing + Abort-on-Drop`) | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **`P50 / P90 / P99 TTFT`** | `380 / 820 / 1,540 ms` | `240 / 410 / 620 ms` | **`165 / 245 / 320 ms` (`100%` within `450ms` SLA)** | **`4.81×` faster P99 TTFT** |
| **Mean `P99 TPOT` vs. Per-Token `P99 ITL`** | `TPOT 14.2ms` vs. **`520.0 ms` Client `P99 ITL`** | `TPOT 12.8ms` vs. `84.0 ms` Server `P99 ITL` | **`P99 TPOT = 11.8 ms` · `Client P99 ITL = 13.4 ms`** | **`6.27×–38.8×` smoother** |
| **Dual-SLA Compliant `Goodput`** | **`54.0%`** | `78.5%` | **`99.6%` (with `<5ms` abort-on-disconnect reclaiming `11%` GPU)** | **`+45.6 pts` Goodput** |
| **Effective Cost (`$/1M Goodput`) & Fleet** | `$0.068 / 1M` (**`80× H200` = `$5.76M`**) | `$0.042 / 1M` (`56× H200`) | **`$0.024 / 1M` (`32× H200` = `$2.30M`)** | **Saves `48× H200` (`-$3.46M`)** |

---

## ✅ Production Readiness Checklist

- [ ] **Track Per-Token `P99 ITL` on Both Server and Client**: Never rely solely on per-request mean `TPOT`;
- [ ] **Set `X-Accel-Buffering: no`, `Cache-Control: no-transform`, and `TCP_NODELAY`** across all L7 gateways and CDNs;
- [ ] **Enforce `85%` HBM KV Admission Control + `<5ms` Client-Disconnect Cancellation** to eliminate preemption stalls and zombie generation waste.
