# Enterprise LLM User Evaluation Metrics (`TTFT / TPOT / ITL / E2EL / Goodput / $/1M`), `P50/P90/P99` Tail-Latency Root-Cause Diagnostics & 5-Scenario SLA Pareto Sizer Guide (`#747`)

> **Language / 语言**: [简体中文](./enterprise-llm-tail-latency-itl-ttft-goodput-pareto-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/llm-tail-latency-itl-ttft-goodput-pareto-sizer-lab.html) · [🧮 Interactive HTML Sizer](../reports/enterprise-llm-tail-latency-itl-ttft-goodput-pareto-sizer.html) · [🃏 7-Card 4:5 Visual Report](../reports/enterprise-llm-tail-latency-itl-ttft-goodput-pareto-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_llm_tail_latency_itl_ttft_goodput_pareto_sizer/run.py)

![Enterprise LLM Tail Latency ITL/TTFT/Goodput Pareto & 5-Scenario SLA Summary](../../assets/svg/enterprise-llm-tail-latency-itl-ttft-goodput-pareto-sizer-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

Why do production dashboards show healthy **average `TPOT = 14.5 ms`** and **`92%` GPU utilization**, while users complain of stuttering voice agents and timing-out IDE code completions?

1. **Request-Level Mean `TPOT` Hides Token-Level `P99 ITL` Piggyback Stalls**:
   - **`TPOT`** averages latency across all output tokens of a request ($\frac{\text{E2EL}-\text{TTFT}}{L_{\text{out}}-1}$), whereas **`ITL` (Inter-Token Latency)** measures every individual step interval $t_k - t_{k-1}$.
   - In colocated `Chunked Prefill`, 4 piggybacked prefill chunks of `88 ms` inside a 200-token stream yield a deceptive **`13.52 ms` Mean TPOT** while spiking **`P99 ITL` to `92.4 ms`**—breaking real-time voice TTS buffers and interactive streaming!
2. **Maximizing Unconstrained `Raw TPS` (`B=128`, $\rho = 93\%$) Collapses `SLA Goodput` to `31.5%` and Inflates Effective Cost by `2.68×`**:
   - By Kingman's queueing equation $W_q \propto \frac{\rho}{1-\rho}\frac{c_a^2+c_s^2}{2}$, pushing cluster utilization $\rho$ from `76%` to `93%` multiplies queueing delay by **`4.4×`** (`P99 TTFT = 2,480 ms`), dropping dual-SLO **`Goodput` from `99.6%` to `31.5%`** and raising effective cost per million compliant tokens from **`$0.053` to `$0.142 / 1M` (`2.68×` more expensive)**.
3. **Pareto-Optimal Engineering (`Asymmetric PD` + `B_max = 36` + $\rho \le 76\%$ + `Envoy GIE` + `SJF` Scheduling)**:
   - Delivers **`145 / 215 / 280 ms` (`P50 / P90 / P99 TTFT`)** and **`11.2 / 13.1 / 14.8 ms` (`P50 / P90 / P99 ITL`)** at **`99.6%` SLA Goodput** on **`36× H200`**, saving **`$3.39M` (`-59.1%`)** over 3 years compared to over-provisioned colocated fleets (`88× H200`).

---

## 📊 2. 4-Way Operating Point & Pareto Goodput Matrix (`300 QPS` Enterprise Traffic)

| Metric | 1. Colocated Overloaded<br>(`32× H200` · `B=128` · $\rho=93\%$) | 2. Colocated Over-Provisioned<br>(`88× H200` · Colocated) | 3. Basic PD Over-Batched<br>(`36× H200` · `B=96`) | 4. `#747` PD + Pareto Sweet Spot<br>**(`36× H200` · `B=36` · $\rho=76\%$ · `GIE`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Unconstrained `Raw TPS / GPU`** | `1,820 tok/s` | `740 tok/s` | `1,650 tok/s` | **`1,510 tok/s` (Sweet Spot)** |
| **`TTFT` (`P50 / P90 / P99`)** | `380 / 1,120 / 2,480 ms` ❌ | `165 / 260 / 390 ms` ✅ | `155 / 230 / 310 ms` ✅ | **`145 / 215 / 280 ms` ✅** |
| **Mean `TPOT` vs. `P99 ITL`** | `22.4 ms` / **`92.4 ms` ❌** | `14.8 ms` / **`58.6 ms` ❌** | `18.6 ms` / `24.5 ms` ❌ | **`12.4 ms` / `14.8 ms` ✅** |
| **Dual-SLO `Goodput %`** | **`31.5%` ❌** | `68.4%` ❌ | `74.2%` ⚠️ | **`99.6%` ✅ (`+68.1 pts`)** |
| **Cluster Effective `Goodput TPS`** | `18,345 tok/s` | `44,542 tok/s` | `44,104 tok/s` | **`54,142 tok/s` (`2.95×` higher)** |
| **3-Year TCO (`USD`)** | `$2,087,808` | `$5,741,472` | `$2,348,784` | **`$2,348,784` (Saves `$3.39M`)** |
| **Effective `$/1M Goodput Tokens`** | **`$0.142 / 1M` ❌** | `$0.161 / 1M` ❌ | `$0.066 / 1M` | **`$0.053 / 1M` (`2.68×` lower)** |

---

## ✅ 3. Pre-Production Architect Checklist

- [ ] **Separate Token-Level `P99 ITL` from Request-Level `Mean TPOT`** on all streaming dashboards.
- [ ] **Cap Online Pool Utilization at $\rho \le 76\%$ and Decode Batch at $B_{\text{max}} \in [32, 48]$**, backfilling off-peak capacity with `T+1` batch jobs.
- [ ] **Enforce `82%` HBM KV Watermark with `L2 Pinned DRAM` Offload** to eliminate PagedAttention preemption recomputation spikes.
