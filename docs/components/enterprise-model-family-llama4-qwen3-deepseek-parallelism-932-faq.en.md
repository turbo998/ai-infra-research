# Enterprise Open-Weight LLM Families (`Dense 32B/70B` vs. `Qwen3-235B-A22B` vs. `Llama-4 Maverick 400B-A17B` vs. `DeepSeek-V3/R1 671B-A37B`) Architecture Teardown, Parallelism (`TP / PP / Attention DP / Expert EP`) & Sizer Guide (`#932`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-faq.md`)](enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#547`)**: **[Open Model Family Teardown, TP/PP/DP/EP Parallelism & Live Sizer H5 Lab](../h5/model-family-llama4-qwen3-deepseek-parallelism-932-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-sizer.html](../reports/enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-cards.html](../reports/enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-cards.html)**
> 🔗 **Related H5 Academy**: [05 Parallelism & Acceleration](../h5-academy/05-parallelism-acceleration.html?lang=en) · [Parallelism Golden Matrix (`#912`)](enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-faq.en.md)

![Enterprise Model Families & TP/DP/EP Parallelism Sizer Summary](../../assets/svg/enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **First Principle: Total Parameters ($P_{\text{total}}$) Set the VRAM Floor, Whereas Active Parameters ($P_{\text{active}}$) Set the HBM Bandwidth & `TPOT` Latency Floor**:
   - **`Llama-3.3-70B / Qwen2.5-72B (Dense)`**: `70B` total / `70B` active (`100%`). Reads `70 GB` FP8 weights per step $\rightarrow$ **`8.8 ms` TPOT** (`114 tok/s`) on `4× H200 (TP=4)`;
   - **`Qwen3-235B-A22B (MoE 128E Top-8)`**: `235B` total (`235 GB` FP8 weights, fitting on a half-node **`4× H200`**), but only **`22B` active (`9.4%`)** $\rightarrow$ reads `22 GB`/step, cutting `TPOT` to **`4.6 ms` (`217 tok/s`, `1.91×` faster than 70B Dense with near-flagship quality)**;
   - **`Llama-4 Maverick (400B-A17B, 128E+1S, iRoPE)`**: `400B` total (`400 GB` FP8 weights on single-node `8× H200`), only **`17B` active (`4.25%`)** $\rightarrow$ **`4.1 ms` TPOT** (`244 tok/s`);
   - **`DeepSeek-V3/R1 (671B-A37B, 256E+1S, MLA)`**: `671B` total (`685 GB` with MTP), **`37B` active (`5.5%`)**, and **`35.14 KB/tok` MLA FP8 KV Cache (`4.66×` smaller than GQA-8)**.
2. **Parallelism Rule (`TP` vs. `Attention DP × Expert EP`)**:
   - Never stretch `TP` across nodes (`TP=16` incurs `122` All-Reduces/tok = `46.5 ms` ITL). Lock `TP ≤ 8` inside NVLink for Dense/Medium MoE, and deploy **`Attention DP = 32 × Expert EP = 32` (`DeepEP` overlap + `EPLB`) + `Block-FP8` + `B ≤ 48` Native `MTP`** for `671B MoE` to lift throughput **`4.48×` (`420 → 1,880 tok/s/GPU`)** and shrink a `600 QPS` fleet from `96× H200 ($6.91M)` to **`32× H200 ($2.30M, saving $4.61M / -66.7%)`**.

| Open-Weight Model Family (`W8A8 FP8`) | Total Params (Weight VRAM) | Active Params/Tok (Ratio) | KV Cache (`FP8`) | Recommended Topology | Low-Batch `TPOT` | Primary Enterprise Fit |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen3-32B` (Dense GQA-8)** | `32B` (`32 GB`) | `32B` (`100%`) | `131.07 KB/tok` | `1× H200 (TP=1)` or `2× L40S` | `5.8 ms` (`172 tok/s`) | FIM code completion, routing, high-QPS extraction |
| **`Llama-3.3-70B` (Dense GQA-8)** | `70B` (`70 GB`) | `70B` (`100%`) | `163.84 KB/tok` | `2–4× H200 (Intra-Node NVLink TP)` | `8.8 ms` (`114 tok/s`) | General RAG, voice Thinker, compliance |
| **`Qwen3-235B-A22B` (MoE 128E)** | `235B` (`235 GB`) | **`22B` (`9.4%`)** | `188.42 KB/tok` | **`4× H200 (Half-Node TP=4 / EP=4)`** | **`4.6 ms` (`217 tok/s`)** | **Sweet-spot enterprise workhorse (`1.91×` faster than 70B)** |
| **`Llama-4 Maverick` (400B-A17B)** | `400B` (`400 GB`) | **`17B` (`4.25%`)** | `98.30 KB/tok` | **`8× H200 (Single-Node TP=8 / EP=8)`** | **`4.1 ms` (`244 tok/s`)** | Native multimodal VLM & long-context reasoning |
| **`DeepSeek-V3/R1` (671B-A37B)** | `671B` (`685 GB` w/ MTP) | **`37B` (`5.5%`)** | **`35.14 KB/tok` (`MLA`)** | **`32× H200 (Attention DP=32 × EP=32)`** | `11.8 ms` (**`5.8 ms` w/ MTP**) | **Frontier `<think>` reasoning, coding, teacher distillation** |

---

## ✅ 2. Pre-Production Checklist

- [ ] Standardize on **`Qwen3-235B-A22B` (`4× H200`)** over legacy `70B Dense` when single-node deployment and sub-`5ms` TPOT are required;
- [ ] Enforce **`Attention DP × Expert EP` (`DeepEP` + `EPLB`)** for multi-node `671B MoE`, and auto-disable `MTP / EAGLE-3` when active `Batch > 48`.
