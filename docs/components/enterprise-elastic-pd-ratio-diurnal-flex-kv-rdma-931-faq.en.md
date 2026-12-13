# Enterprise Diurnal Elastic PD Disaggregation (`Elastic P:D Ratio & 25% Flex Dual-Role Nodes`), Cross-Node KV Cache `GPUDirect RDMA` Bandwidth Math & 4-Stack Selection Guide (`#931`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-elastic-pd-ratio-diurnal-flex-kv-rdma-931-faq.md`)](enterprise-elastic-pd-ratio-diurnal-flex-kv-rdma-931-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#546`)**: **[Open Diurnal Elastic PD Ratio, 25% Flex Zero-Reload Flip & KV RDMA Sizer H5 Lab](../h5/elastic-pd-ratio-diurnal-flex-kv-rdma-931-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-elastic-pd-ratio-diurnal-flex-kv-rdma-931-sizer.html](../reports/enterprise-elastic-pd-ratio-diurnal-flex-kv-rdma-931-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-elastic-pd-ratio-diurnal-flex-kv-rdma-931-cards.html](../reports/enterprise-elastic-pd-ratio-diurnal-flex-kv-rdma-931-cards.html)**
> 🔗 **Related H5 Academy**: [04 PD Disaggregation & KV Handoff](../h5-academy/04-pd-disaggregation.html?lang=en) · [PD Disaggregation Boundary (`#911`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-faq.en.md)

![Enterprise Diurnal Elastic PD Disaggregation & KV RDMA Sizer Summary](../../assets/svg/enterprise-elastic-pd-ratio-diurnal-flex-kv-rdma-931-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

While **Prefill-Decode (PD) Disaggregation** eliminates the `94.0 ms` `P99 ITL` stalls of colocated serving, a **static `1P : 1D` split** creates a massive capacity trap across a 24-hour enterprise cycle: **daytime `16K` RAG traffic (`Out = 256`) demands a `5P : 3D` ratio (`20P : 12D`), whereas nighttime `<think>` reasoning and SWE agents (`4K` input / `2,048` output) invert the requirement to `3P : 5D` (`12P : 20D`)**, forcing static architectures to over-provision `64× H200` (`$4.61M`).

1. **Zero-Reload `25% Flex Dual-Role` Nodes (`12P + 8 Flex + 12D = 32× H200`)**:
   - Because Prefill and Decode nodes host the exact same model weights in HBM, reserving **`8× H200` (`25%` of a `32× H200` cluster) as `Flex Dual-Role` instances** allows the `NVIDIA Dynamo` router to drain in-flight sequences and flip role assignments in **`200 ms` with zero weight reloading** — morphing from **`20P : 12D`** by day to **`12P : 20D`** by night and saving **`32× H200` (`-$2.30M / -50.0%`)**.
2. **Cross-Node KV Cache RDMA Math (`1,310 GB/s ➔ 35.1 GB/s`, `-97.3%`)**:
   - Combining **`80%` KV-aware prefix routing + `DeepSeek MLA FP8` (`35.14 KB/tok` vs. `163.84 KB/tok` GQA-8) + layer-wise pipelined `GPUDirect RDMA`** shrinks per-request cross-node transfer from `2.62 GB` to **`115.1 MB`** and hides `99.8%` of transfer time inside layer compute (**`0.38 ms` exposed handoff**, **`11.4 ms` `P99 ITL`**, **`99.6%` Goodput**).

| Metric (`500 QPS` Diurnal Enterprise Workload) | ⛔ Colocated (`Chunked Prefill`, `48× H200`) | ⚠️ Static Disaggregated (`32P + 32D = 64× H200`) | ✅ Elastic PD (`12P + 8 Flex + 12D = 32× H200` + `Dynamo/Mooncake`) | Architect Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **Daytime `16K RAG` `P99 TTFT`** | `1,680 ms` | `310 ms` (`20` D-GPUs idle) | **`320 ms` (`8` Flex GPUs flip to P = `20P:12D`)** | **`5.25×` faster TTFT** |
| **Streaming Smoothness `P99 ITL`** | **`94.0 ms` (Prefill chunks stall Decode)** | `11.6 ms` | **`11.4 ms` (`0` Prefill interference on Decode)** | **`8.25×` smoother streaming** |
| **Cross-Node KV Traffic & Exposed Latency** | `0 MB` (local, high contention) | `536 MB/req` (`+11.9 ms`) | **`115.1 MB/req` (`35.1 GB/s` cluster, `+0.38 ms` exposed)** | **`-97.3%` network traffic** |
| **SLA-Compliant `Goodput`** | `52.4%` | `99.4%` | **`99.6%`** | **Near-zero SLA violations** |
| **Total GPU Fleet & 3-Year TCO** | `48× H200` (`$3.46M`) | `64× H200` (`$4.61M`) | **`32× H200` (`$2.30M`)** | **Saves `$2.30M (-50.0%)` vs. Static PD** |

---

## 💬 2. Step-by-Step P:D Ratio & KV RDMA Bandwidth Formulas

1. **Dynamic P:D Ratio Formula**:
   $$\frac{N_P}{N_D} = \frac{\lceil \text{QPS} \times I \times (1 - h_{\text{cache}}) / \text{Thru}_P \rceil}{\lceil \text{QPS} \times O / \text{Thru}_D \rceil}$$
   - **Daytime (`16K in / 256 out`, `75%` cache)**: $N_P = \lceil 2,048,000 / 105,000 \rceil = 20$, $N_D = \lceil 128,000 / 11,200 \rceil = 12 \implies \mathbf{20P : 12D\ (5:3)}$;
   - **Nighttime (`4K in / 2,048 out`, `50%` cache)**: $N_P = 12$, $N_D = 20 \implies \mathbf{12P : 20D\ (3:5)}$.
2. **Cross-Node KV Cache Bandwidth Formula**:
   $$\text{BW}_{\text{KV}} = \text{QPS} \times I \times (1 - h_{\text{cache}}) \times \text{Bytes/tok}$$
   - With `MLA FP8` (`35.14 KB/tok`) and `80%` prefix hit (`0.75` target-pool locality), cluster RDMA traffic is **`35.1 GB/s`** (`1.76 GB/s` per P-GPU = `3.9%` of a single `400G RoCEv2` NIC).

---

## ✅ 3. Pre-Production Checklist

- [ ] Use **Colocated + Chunked Prefill (`2048`)** when `≤16 GPUs`, `I < 2K`, or without RDMA; enforce **PD Disaggregation** when `≥16 GPUs`, `I ≥ 4K`, and `≥100G RDMA` is available;
- [ ] Configure **`25%` of the fleet as `Flex Dual-Role` nodes** managed by `NVIDIA Dynamo` to flip P↔D roles in `200 ms` without reloading model weights;
- [ ] Enable **layer-wise pipelined `GPUDirect RDMA`** (`Mooncake` / `NIXL`) so `99.8%` of KV transfer overlaps with Prefill layer execution.
