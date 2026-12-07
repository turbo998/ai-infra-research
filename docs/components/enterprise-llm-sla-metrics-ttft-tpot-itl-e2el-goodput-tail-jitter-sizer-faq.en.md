# Enterprise LLM Evaluation Metrics (`TTFT` / `TPOT` / `ITL` / `E2EL` / `Goodput` / `$/1M Effective Tokens`), P99 Tail-Jitter Root-Cause Diagnosis & SLA Sizer (#841)

> **Executive Summary (3-Minute Read)**: When benchmarking **`500 QPS` enterprise LLM services (`8,192` input tokens, `512` output tokens)**, relying on **request-averaged `TPOT` (`P50 = 12.5ms, P99 = 19.8ms`) instead of token-level Inter-Token Latency (`P99 ITL`)** creates a dangerous blind spot: a single `320ms` HBM KV eviction/recompute stall or `48ms` co-resident Prefill chunk averages out to just `+0.6ms` across 511 output tokens, masking **`82.0 ms` P99 token-level `ITL` freezes** that break real-time voice TTS buffers and IDE completions, dragging **SLA-compliant Goodput down to `54.0%`** (`$0.068` per 1M effective goodput tokens), and forcing **`80× H200` GPUs (`$5.76M` 3-year TCO)**. By engineering a **4-Layer Tail-Hardened Serving Stack**—(1) **Zero-GIL Multi-Process Engine Loop (`vLLM V1 / SGLang` isolating Rust tokenization/detokenization & SSE I/O from the GPU scheduler, cutting host jitter from `+18ms` to `<0.8ms`)**, (2) **`85%` HBM Admission Gate + Async Host DDR5 Swap (`0` mid-stream KV preemption stalls)**, (3) **PD Disaggregation (`0ms` Prefill chunk interference on Decode)**, and (4) **Client-Disconnect & Deadline Early Shedding**—enterprises compress `P99 ITL` **`6.12×` (`82.0 → 13.4 ms`)**, cut `P99 TTFT` to **`245 ms`**, lift SLA Goodput to **`99.6%` (`$0.024 / 1M` effective tokens)**, and shrink the fleet from `80× H200` to **`32× H200` (`-60.0%`, saving `$3.46M` over 3 years)**.

![Enterprise LLM Metrics TTFT/TPOT/ITL/E2EL/Goodput & P99 Tail-Jitter RCA Sizer](../../assets/svg/enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-jitter-sizer-faq-summary.svg)

---

## 1. Executive Summary Card: Core LLM Evaluation Metrics & Tail-Jitter RCA

| Metric / Dimension | ⛔ Untuned Pool (Request-Mean TPOT Audit) | ✅ Tail-Hardened Goodput Pool (Token-Level ITL Audit) | Mathematical Definition & Guardrail |
| :--- | :--- | :--- | :--- |
| **Median vs. Request-Mean `TPOT`** | `P50 = 12.5 ms` · `P99 Request Mean = 19.8 ms` | **`P50 = 10.8 ms` · `P99 Request Mean = 12.2 ms`** | $\text{TPOT} = (\text{E2EL} - \text{TTFT}) / (S_{\text{out}} - 1)$ hides single-step freezes |
| **True Token-Interval Tail (`P99 ITL`)** | **`82.0 ms`** (`+48ms` Prefill + `+18ms` GIL + `+320ms` KV) | **`13.4 ms` (`6.12×` lower tail jitter, `<15ms` SLA)** | $\text{ITL}_k = t_k - t_{k-1}$ across all $N \times (S_{\text{out}}-1)$ intervals |
| **First-Token Tail (`P99 TTFT`)** | `1,350 ms` | **`245 ms` (`5.51×` faster)** | $t_{\text{first\_token}} - t_{\text{request\_arrived}}$ |
| **SLA-Compliant `Goodput` & Effective Cost** | `54.0%` (`$0.068 / 1M` effective goodput tokens) | **`99.6%` (`+45.6 pts`, `$0.024 / 1M` effective tokens)** | $\text{Effective Cost} = \text{Raw Cost} / \text{Goodput}\%$ |
| **Serving Fleet & 3-Year TCO** | **`80× H200` (`$5.76M`)** | **`32× H200` (`$2.30M`)** | **`-$3.46M` saved (`-60.0%` GPUs)** |

---

## 2. Companion Interactive Tools & Reproducible Model

- 📱 **456th Interactive H5 Learning Lab**: [`docs/h5/llm-sla-metrics-ttft-tpot-itl-goodput-tail-lab.html`](../h5/llm-sla-metrics-ttft-tpot-itl-goodput-tail-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-jitter-sizer.html`](../reports/enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-jitter-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-jitter-sizer-cards.html`](../reports/enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-jitter-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_llm_sla_metrics_ttft_tpot_itl_e2el_goodput_tail_jitter_sizer/run.py`](../../experiments/enterprise_llm_sla_metrics_ttft_tpot_itl_e2el_goodput_tail_jitter_sizer/run.py)
