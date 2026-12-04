# Enterprise LLM Model Family & Parallelism Sizer Guide: Dense (`70B / 405B`) vs. Sparse MoE (`235B-A22B / 671B-A37B`) Three-Watermark Divergences, `TP/PP/DP/EP` Communication Costs & Compounding Acceleration Stack (`#746`)

> **Language / 语言**: [简体中文](./enterprise-dense-70b-405b-vs-moe-235b-671b-parallelism-three-watermark-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/dense-70b-405b-vs-moe-235b-671b-parallelism-sizer-lab.html) · [🧮 Interactive HTML Sizer](../reports/enterprise-dense-70b-405b-vs-moe-235b-671b-parallelism-three-watermark-sizer.html) · [🃏 7-Card 4:5 Visual Report](../reports/enterprise-dense-70b-405b-vs-moe-235b-671b-parallelism-three-watermark-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_dense_70b_405b_vs_moe_235b_671b_parallelism_sizer/run.py)

![Enterprise Dense 70B/405B vs Sparse MoE 235B/671B Parallelism & 3-Watermark Sizer Summary](../../assets/svg/enterprise-dense-70b-405b-vs-moe-235b-671b-parallelism-three-watermark-sizer-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

When sizing an enterprise private LLM platform (`200 QPS` peak, average input $L_{\text{in}} = 16,384$ tokens with `70%` prefix-cache hit $\implies 4,915$ uncached tokens, average output $L_{\text{out}} = 512$ tokens, strict SLOs of $\text{P99 TTFT} \le 350\text{ ms}$ and $\text{P99 TPOT} \le 15.0\text{ ms}$), Cloud & AI Solution Architects must choose both the **model architecture (`Dense 70B / 405B` vs. `Sparse MoE 235B-A22B / 671B-A37B`)** and the **parallelism strategy (`TP / PP / Attention DP / Expert EP`)**:

1. **Why Sparse MoE Decouples Watermark #1 ($N_{\text{mem}} \propto P_{\text{total}}$) from Watermarks #2 & #3 ($N_{\text{bw}}, N_{\text{compute}} \propto P_{\text{active}}$)**:
   - **`Llama-3.1-405B Dense FP8` (`405B` active per token)** must stream all **`412 GB`** of weights from HBM on every single Decode step and execute `810 GFLOPs/token` in Prefill, requiring **`96× H200` (`$6.26M` 3-year TCO)** while missing TPOT SLO (`26.8 ms`).
   - **`Qwen3-235B-A22B MoE FP8` (`235B` total, `22B` active = `9.4%`)** fits inside a single 8-GPU `H200` node (`240 GB` weights, zero cross-node RDMA required) while executing **`68.8%` fewer Prefill FLOPs than `70B Dense`**, matching `70B Dense` fleet size (**`24× H200` · `$1.57M` 3-year TCO**) at **`210 ms` `P99 TTFT` and `9.2 ms` `P99 TPOT`**.
   - **`DeepSeek-V3/R1 671B-A37B MoE FP8` (`671B` total, `37B` active = `5.5%` + `MLA` `34.31 KiB/tok`)** consumes **`10.9×` fewer Prefill FLOPs** and **`86.4%` less KV memory** than `405B Dense`. Paired with **Asymmetric PD (`Prefill TP=4×DP` + `Decode Attention DP × Wide-EP` + `DeepEP IBGDA` + Native `MTP`)**, it serves `200 QPS` on **`36× H200`** (`295 ms` TTFT, `13.8 ms` TPOT, `99.5%` Goodput), **cutting GPU count by `-62.5%` (`96 → 36× H200`) and saving `$3.91M` over 3 years** vs. `405B Dense`!

---

## 📊 2. Quantitative 5-Way Model & Parallelism Selection Matrix (`200 QPS @ 16K`)

| Evaluation Metric | 1. `405B Dense FP8`<br>(`Colocated TP=8`) | 2. `671B MoE` Misconfigured<br>(`Cross-Node TP=16` ❌) | 3. `70B Dense FP8`<br>(`PD: TP=2×DP + EAGLE-3`) | 4. `Qwen3-235B-A22B MoE`<br>**(`Intra-Node TP=4/EP=8 + MTP`)** | 5. `DeepSeek 671B-A37B`<br>**(`Asymmetric PD + Attn-DP×EP + MTP`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3 Watermarks ($N_{\text{mem}} / N_{\text{bw}} / N_{\text{comp}}$)** | `56 / 88 / 96` GPUs | `32 / 80 / 64` GPUs | `22 / 20 / 24` GPUs | **`20 / 18 / 24` GPUs** | **`28 / 32 / 36` GPUs** |
| **Provisioned `H200` Fleet** | `96× H200` | `80× H200` | `24× H200` | **`24× H200` (`0` Cross-Node RDMA)** | **`36× H200` (`-62.5%` vs. `405B`)** |
| **`P99 TTFT` (`SLO ≤ 350ms`)** | `620.0 ms` ❌ | `890.0 ms` ❌ | `240.0 ms` ✅ | **`210.0 ms` ✅** | **`295.0 ms` ✅** |
| **`P99 TPOT` (`SLO ≤ 15ms`)** | `26.8 ms` ❌ | `68.5 ms` ❌ | `11.8 ms` ✅ | **`9.2 ms` ✅** | **`13.8 ms` ✅ (`4.96×` faster)** |
| **Dual-SLO `Goodput`** | `54.0%` | `28.5%` ❌ | `99.4%` | **`99.7%`** | **`99.5%`** |
| **3-Year All-In TCO (`USD`)** | `$6,263,424` | `$5,219,520` | `$1,565,856` | **`$1,565,856`** | **`$2,348,784` (Saves `$3.91M`)** |
| **Effective `$/1M Goodput Tokens`** | `$0.168 / 1M` | `$0.265 / 1M` | `$0.036 / 1M` | **`$0.034 / 1M`** | **`$0.051 / 1M` (`3.29×` lower)** |

---

## ✅ 3. Pre-Production Architect Checklist

- [ ] **Standardize on `Qwen3-235B-A22B FP8` for Single-Node HGX Deployments**: Delivers frontier-class reasoning on a single 8-GPU node without cross-node RDMA fabric.
- [ ] **Never Run Cross-Node `TP=16` on `671B MoE`**: Use `Attention DP × Expert EP (DeepEP IBGDA)` + `EPLB` + native `MTP` in Decode pools.
- [ ] **Prefer `TP=2 × DP=4` over `TP=8` for `70B FP8` on `H200/B200`**: Minimizes NVLink AllReduce barriers while preserving full HBM capacity utilization.
