# Enterprise 3-Watermark GPU Sizer, Exact TPM/TPS/PTU Conversion, Little's Law Concurrency & 5-Workload SLA Matrix (#836)

> **Executive Summary (3-Minute Read)**: When sizing an enterprise LLM cluster for **`50,000` daily active users (`400 QPS` peak, `8,192` input tokens, `512` output tokens)**, Cloud & AI Solution Architects face two costly anti-patterns: **(1) Mean-TPS Division**—dividing aggregate cluster tokens/sec by maximum batch throughput while ignoring HBM memory-bandwidth bounds on `TPOT` and **Little's Law** in-flight concurrency, which spikes `P99 TTFT` to `1,920ms`, `P99 TPOT` to `38.4ms`, and collapses SLA-compliant **Goodput to `58.8%`**; or **(2) Blind `3×` Peak Over-Padding**—budgeting uncached `8K` prefill and uncompressed KV Cache for every query, stranding **`96× H200` GPUs (`$6.91M` 3-year TCO)** at `<38%` average utilization. By applying the **Three-Watermark Hand-Calculation Framework (`N_GPU = max(N_mem, N_bw, N_compute)`) + Little's Law (`B_active = QPS × E2EL = 3,144`) + Prefix-Discounted PTU Normalization**: Watermark 1 (HBM Memory Capacity with `DeepSeek MLA FP8` at `35.14 KB/tok`—`4.66×` smaller than `GQA-8` and `74.6×` smaller than `MHA`) requires **`N_mem = 32× H200`**; Watermark 2 (HBM Bandwidth Bound to hold `P99 TPOT = 13.8ms <= 14.5ms` at `68.97 tok/s/user`) is the **binding constraint at `N_bw = 40× H200`**; and Watermark 3 (Prefill Compute with `82.0%` Prefix Cache hit rate, converting `208.9M` raw TPM into **`99.9M` Cloud Weighted TPM / `333` PTUs**) requires **`N_compute = 28× H200`**. Sizing to $N_{\text{GPU}} = \max(32, 40, 28) = \mathbf{40\times\text{H200}}$ delivers **`99.6%` SLA Goodput (`$0.028 / 1M Tokens`)** while cutting fleet size by **`-58.3%` (`96 → 40× H200`, saving `$4.03M` over 3 years)**.

![Enterprise 3-Watermark GPU Sizer, TPM/TPS/PTU Conversion & Little's Law SLA Blueprint](../../assets/svg/enterprise-gpu-capacity-sizer-three-watermarks-tpm-tps-ptu-littles-law-faq-summary.svg)

---

## 1. Executive Summary Card (Architect's Quick-Glance Matrix)

| Dimension | ⛔ Mean-TPS Division (Under-Sized) | ⚠️ Blind `3×` Peak Over-Padding (Baseline) | ✅ 3-Watermark Sizer + Little's Law + MLA/Prefix (Target) | Hand-Calculation Formula & Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **Sizing Method & Binding Watermark** | Divides total TPS by max batch TPS | Ignores Prefix Cache & MLA compression | **`N_GPU = max(N_mem=32, N_bw=40, N_comp=28) = 40× H200`** | **Watermark 2 (HBM Bandwidth `N_bw=40`) is binding** |
| **Little's Law Concurrency ($B_{\text{active}}$)** | Unmodeled (causes KV OOM preemption) | `3,740` streams (long queueing inflates E2EL) | **`3,144` concurrent streams (`400 QPS × 7.86s E2EL`)** | $B_{\text{active}} = \text{QPS} \times [\text{TTFT} + (S_{\text{out}}-1)\cdot\text{TPOT}]$ |
| **Tail Latency (`P99 TTFT / TPOT`)** | `1,920 ms` / `38.4 ms` (SLA breach) | `410 ms` / `14.2 ms` | **`P99 TTFT = 340 ms` · `P99 TPOT = 13.8 ms` (`68.97 tok/s/user`)** | Meets `<450ms TTFT` & `<14.5ms TPOT` interactive SLOs |
| **SLA-Compliant Goodput** | `58.8%` (`41.2%` requests violate SLO) | `99.1%` (via brute-force over-provisioning) | **`99.6%` (`$0.028 / 1M Tokens` effective goodput cost)** | $\text{Goodput} = \text{RPS}_{\text{SLA-compliant}} / \text{RPS}_{\text{total}}$ |
| **Fleet Size, Cloud PTUs & 3-Yr TCO** | `24× H200` (collapses under peak) | **`96× H200` (`$6.91M` 3-Yr TCO)** | **`40× H200` (or `333` Cloud PTUs, `$2.88M` 3-Yr TCO)** | **`-$4.03M` saved (`-58.3%` GPUs over 3 years)** |

---

## 2. Core Hand-Calculation Formulas for Solution Architects

1. **Little's Law In-Flight Concurrency Bridge**:
   $$\text{E2EL} = \text{TTFT} + (S_{\text{out}} - 1) \times \text{TPOT} = 0.34\text{s} + 511 \times 0.0138\text{s} \approx 7.86\text{s}, \quad B_{\text{active}} = \text{QPS} \times \text{E2EL} = 400 \times 7.86 = 3,144$$
2. **Three-Watermark GPU Bound**:
   - **Watermark 1 (HBM Memory Capacity)**: $M_{\text{total}} = \frac{M_{\text{weights}} + B_{\text{active}} \cdot S_{\text{seq}} \cdot \text{KV}_{\text{byte/tok}} + M_{\text{act+graph}}}{0.85} \Rightarrow N_{\text{mem}} = 32\times\text{H200}$ (`MLA FP8` = `35.14 KB/tok` vs. `GQA-8 FP8` = `163.84 KB/tok` vs. `MHA BF16` = `2,621.44 KB/tok`).
   - **Watermark 2 (HBM Bandwidth Bound on Minimum TPOT)**: $\text{TPOT}_{\min} \approx \frac{P_{\text{active}} \cdot b_w + B_{\text{local}} \cdot S_{\text{seq}} \cdot \text{KV}_{\text{byte/tok}}}{N_{\text{TP/EP}} \cdot \text{BW}_{\text{HBM}} \cdot 0.72} \le 14.5\text{ms} \Rightarrow \mathbf{N_{\text{bw}} = 40\times\text{H200}}$ (Binding!).
   - **Watermark 3 (Prefill Compute & Cloud PTU Conversion)**: With `82.0%` Prefix Cache hit rate, $\text{TPM}_{\text{weighted}} = \text{TPM}_{\text{in,uncached}} + 0.2 \cdot \text{TPM}_{\text{in,cached}} + 4.0 \cdot \text{TPM}_{\text{out}} = 99.9\text{M TPM} \approx \mathbf{333\text{ PTUs}}$ ($\mathbf{N_{\text{compute}} = 28\times\text{H200}}$).

---

## 3. Companion Interactive Tools & Reproducible Model

- 📱 **Interactive H5 Learning Lab**: [`docs/h5/gpu-capacity-three-watermarks-tpm-tps-ptu-lab.html`](../h5/gpu-capacity-three-watermarks-tpm-tps-ptu-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-gpu-capacity-sizer-three-watermarks-tpm-tps-ptu-littles-law.html`](../reports/enterprise-gpu-capacity-sizer-three-watermarks-tpm-tps-ptu-littles-law.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-gpu-capacity-sizer-three-watermarks-tpm-tps-ptu-littles-law-cards.html`](../reports/enterprise-gpu-capacity-sizer-three-watermarks-tpm-tps-ptu-littles-law-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_gpu_capacity_sizer_three_watermarks_tpm_tps_ptu_littles_law/run.py`](../../experiments/enterprise_gpu_capacity_sizer_three_watermarks_tpm_tps_ptu_littles_law/run.py)
