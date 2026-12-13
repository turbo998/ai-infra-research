# Enterprise LLM Benchmarking & Capacity Acceptance Methodology (`AIPerf / GenAI-Perf / GuideLLM`): Open-Loop Poisson Arrival, Log-Normal Length & `Goodput` Pareto Sizer (`#929`)

> 🌐 **Language**: **[简体中文 (`enterprise-llm-benchmarking-aiperf-guidellm-poisson-goodput-pareto-929-faq.md`)](enterprise-llm-benchmarking-aiperf-guidellm-poisson-goodput-pareto-929-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#544`)**: **[Open AIPerf / GuideLLM Benchmarking Traps, Pollaczek-Khinchine Queueing & Goodput Pareto H5 Lab](../h5/llm-benchmarking-aiperf-guidellm-pareto-929-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-llm-benchmarking-aiperf-guidellm-poisson-goodput-pareto-929-sizer.html](../reports/enterprise-llm-benchmarking-aiperf-guidellm-poisson-goodput-pareto-929-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-llm-benchmarking-aiperf-guidellm-poisson-goodput-pareto-929-cards.html](../reports/enterprise-llm-benchmarking-aiperf-guidellm-poisson-goodput-pareto-929-cards.html)**
> 🔗 **Related Deep Dives**: [TPM/TPS & Goodput Metrics (`#915`)](enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-faq.en.md) · [Three-Watermark GPU Sizer (`#914`)](enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq.en.md)

![Enterprise LLM Benchmarking AIPerf GuideLLM & Goodput Pareto Summary](../../assets/svg/enterprise-llm-benchmarking-aiperf-guidellm-poisson-goodput-pareto-929-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Reject the Three Vendor "Vanity Benchmark" Traps**:
   - **Trap #1 (Repeated Dummy Prompt → `100%` Fake Prefix Hit)**: Sending the exact same prompt string causes `vLLM / SGLang` to hit `100%` Prefix Cache and skip Prefill compute entirely. Always salt unique token IDs outside the controlled shared-prefix block.
   - **Trap #2 (Closed-Loop Fixed Concurrency vs. Open-Loop Poisson Arrival)**: Closed-loop clients throttle themselves when the server slows down, hiding real-world Poisson micro-burst queueing.
   - **Trap #3 (Uniform `128/128` Lengths vs. Log-Normal Tail Variance)**: By the **Pollaczek-Khinchine ($M/G/1$) queueing formula** $W_q \propto \frac{\rho}{1-\rho} \cdot \frac{1 + CV_s^2}{2}$, real Log-Normal prompts ($CV_s^2 \approx 3.2$) produce **`4.2×` higher queueing delay** than uniform prompts ($CV_s^2 = 0$) at the exact same utilization $\rho$.
2. **Size at the `82%` `AIPerf / GuideLLM` Goodput Pareto Knee (`64 → 28× H200`, `-$2.59M`)**:
   - Operating at the **`82%` Pareto Knee** locks SLA-compliant **Goodput at `99.6%`** (`380 ms` P99 TTFT / `12.2 ms` P99 ITL), avoiding emergency post-launch over-provisioning (`28× H200` at `$2.02M` vs. `64× H200` at `$4.61M`, saving `$2.59M / -56.2%`).

| Dimension | ⛔ Vendor Vanity Benchmark (Closed-Loop + Repeated Prompt) | ✅ **`AIPerf / GuideLLM` Open-Loop Poisson + Log-Normal @ `82%` Pareto Knee** | Architectural Gain |
| :--- | :--- | :--- | :--- |
| **Arrival & Length Model** | Closed-loop `B=64` · Uniform `128/128` | **Open-loop `Poisson(λ)` · Log-Normal (`CV^2=3.2`) + salted prefix** | **Matches production physics** |
| **Production SLA Goodput** | `41.2%` (`58.8%` requests violate SLO) | **`99.6%` (`2,180` compliant `tok/s/GPU`)** | **Zero Day-1 SLA collapse** |
| **Production `P99 TTFT` / `ITL`** | `2,650 ms` / `68.0 ms` | **`380 ms` / `12.2 ms`** | **`6.97×` lower tail latency** |
| **Fleet Size & 3-Year TCO** | `64× H200` (`$4.61M` panic over-buy) | **`28× H200` (`$2.02M` rightsized)** | **Saves `$2.59M (-56.2%)`** |

---

## ✅ 2. Pre-Production Checklist

- [ ] **Require `AIPerf / GenAI-Perf` or `GuideLLM` open-loop Poisson QPS sweeps** with unique token salting and Log-Normal length distributions;
- [ ] **Set KEDA auto-scaling thresholds at the `80%–84%` Goodput Pareto knee**, never at `95%+` raw TPS saturation.
