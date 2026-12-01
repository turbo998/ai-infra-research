# Enterprise Attention & State Cache Architecture Selection (`MHA` vs. `GQA-8` vs. `DeepSeek MLA` vs. `3:1 Hybrid Linear Attention / Mamba-2`), Three-Watermark Shifts, Cross-Node `PD` `KV` Bandwidth & `64K–256K` Long-Context GPU Capacity Sizer (`#693`)

> **Language / 语言**: [简体中文](./enterprise-attention-kv-architecture-mha-gqa-mla-hybrid-ssm-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/attention-kv-architecture-mha-gqa-mla-hybrid-ssm-sizer-lab.html) · [🧮 Interactive Capacity Sizer](../reports/enterprise-attention-kv-architecture-mha-gqa-mla-hybrid-ssm-sizer.html) · [🃏 7-Card 4:5 Visual Report](../reports/enterprise-attention-kv-architecture-mha-gqa-mla-hybrid-ssm-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_attention_kv_architecture_mha_gqa_mla_hybrid_ssm_sizer/run.py)

---

## 📌 3-Minute Executive Summary for Cloud & AI Solution Architects

When sizing `64K–256K` long-context enterprise RAG, repository intelligence, and multi-turn Agent platforms, sizing solely by parameter count ("it's a 70B-class model") leads to severe under-provisioning. **Once context length $L_{\text{in}} \ge 32\text{K}$, over 80% of GPU HBM capacity (Watermark 1 $N_{\text{mem}}$), Decode HBM bandwidth (Watermark 2 $N_{\text{bw}}$), and cross-node PD Disaggregation RDMA traffic are dictated by the model's attention/state cache architecture rather than model weights.**

For a **`150 QPS` peak (`96 QPS` average, mean $L_{\text{in}}=65,536$ tokens with `60%` prefix cache hit = `26,214` uncached delta tokens/req, $L_{\text{out}}=512$, SLA: $\text{P99 TTFT} \le 650\text{ ms}$ and $\text{P99 TPOT} \le 22\text{ ms}$)** enterprise document intelligence platform, this playbook establishes exact hand-calculable formulas and architecture decisions:

1. **Exact Per-Token KV Footprint Formulas Across Four Production Architectures (`74.8×` Spread at `64K`!)**:
   - **① Standard `MHA` (`80` layers, `64` KV heads, $d_h=128$, `BF16`)**:
     $$\text{Bytes/tok}_{\text{MHA}} = 2 \times 80 \times 64 \times 128 \times 2 = \mathbf{2,560.0\text{ KiB/tok}}\quad (\mathbf{160.0\text{ GiB/seq}}\text{ at }64\text{K})$$
     An `8× H200` node (`1,128 GB` HBM) fits at most **`6` concurrent sequences** after weights—completely unviable in production.
   - **② Grouped-Query Attention `GQA-8` (`Llama-3.3-70B / Qwen2.5-72B`, `80` layers, `8` KV heads, $d_h=128$)**:
     $$\text{Bytes/tok}_{\text{GQA8-BF16}} = \mathbf{320.0\text{ KiB/tok}}\ (20.0\text{ GiB}),\quad \text{Bytes/tok}_{\text{GQA8-FP8}} = \mathbf{160.0\text{ KiB/tok}}\ (10.0\text{ GiB at }64\text{K})$$
     Even with Per-Head `FP8-KV`, decoding at `B=32` reads **`320 GB` of KV Cache per step** (`4.44×` the `72 GB` weights), pushing `B=32 P99 TPOT` to **`38.2 ms`**.
   - **③ Multi-head Latent Attention `DeepSeek MLA` (`61` layers, compressed latent $d_c=512$ + decoupled RoPE $d_R=64$, `FP8` weight-absorbed)**:
     $$\text{Bytes/tok}_{\text{MLA-FP8}} = 61 \times (512 + 64) \times 1 = \mathbf{34.3125\text{ KiB/tok}}\quad (\mathbf{2.14\text{ GiB/seq}}\text{ at }64\text{K})$$
     By absorbing up-projection matrices into Query and Output projections during inference, `MLA` caches only a `576`-byte latent per layer—**`4.66×` smaller than `GQA-8 FP8`** and **`9.35×` smaller than `GQA-8 BF16`**—fitting **`312` sequences per `8× H200` node** at **`14.6 ms` `P99 TPOT`** and **`97.6%`** `64K` needle accuracy.
   - **④ `3:1` Hybrid Linear Attention / Mamba-2 + GQA-8 (`Qwen3-Next / Nemotron-H / Jamba` pattern: `60` linear/SSM $O(1)$ layers + `20` full `GQA-8 FP8` layers)**:
     $$\text{KV}(L)_{\text{Hybrid}} = 18.0\text{ MiB}_{\text{SSM}} + L \times \mathbf{40.0\text{ KiB/tok}}\quad (\mathbf{2.52\text{ GiB/seq}}\text{ at }64\text{K})$$
     Cuts linear KV slope by **`-75.0%`** while replacing quadratic $O(L^2)$ prefill with linear $O(L)$ scan in `75%` of layers (`13.8 ms` `P99 TPOT`).
2. **Slashing Cross-Node `PD Disaggregation` RDMA Bandwidth by `-78.5%`**:
   - At `150 QPS` (`26,214` delta tokens/req), `GQA-8 FP8` requires **`614.4 GB/s`** cluster RDMA (`1,228.8 GB/s` in BF16), saturating `14` `400G` rails. Switching to **`MLA FP8` (`131.8 GB/s`) or `3:1 Hybrid FP8` (`153.6 GB/s`)** cuts cross-node KV RDMA traffic by **`-78.5%`**.
3. **End-to-End Fleet & 3-Year TCO Impact**:
   - Compared with **Scheme A (`GQA-8 BF16` colocated `96× H200` at `$2.09M/yr`, `48.5%` Goodput)** and **Scheme B (`GQA-8 FP8 + PD` `56× H200` at `$1.22M/yr`)**, **Scheme C (`MLA / 3:1 Hybrid FP8 + PD` on `12P + 16D = 28× H200`)** cuts GPUs by **`-70.8%` (`96 → 28`)**, accelerates `P99 TTFT` **`9.48×` (`2,940 → 310 ms`)**, cuts `P99 TPOT` **`4.68×` (`68.4 → 14.6 ms`)**, lifts `SLA Goodput` to **`99.6%`**, and saves **`$4,436,592` over 3 years** (`$0.104 / 1M Goodput Tokens`).

![Enterprise Attention & State Cache Architecture Selection Summary](../../assets/svg/enterprise-attention-kv-architecture-mha-gqa-mla-hybrid-ssm-sizer-faq-summary.svg)

---

## 📊 Three-Scheme Capacity, Latency, RDMA Bandwidth & 3-Year TCO Matrix (`150 QPS @ 64K`)

| Dimension | Scheme A: `GQA-8 BF16` Colocated Baseline<br>(`96× H200` SLA Breach / `128×` Brute-Force) | Scheme B: `GQA-8 Per-Head FP8-KV` + `PD`<br>(`24P + 32D = 56× H200`) | Scheme C (`#693` Recommended): `MLA / 3:1 Hybrid FP8` + `PD`<br>(`12P + 16D = 28× H200`) |
| :--- | :---: | :---: | :---: |
| **Total Fleet (`H200 141GB`)** | `96× H200` (`128×` for SLA) | `56× H200` (`24P + 32D`) | **`28× H200` (`12P + 16D`, `-70.8%` vs. Scheme A)** |
| **Per-Sequence `64K` KV Size** | `20.00 GiB / seq` | `10.00 GiB / seq` | **`2.14 GiB (MLA) / 2.52 GiB (Hybrid)` (`-89.3%`)** |
| **Cluster PD RDMA KV Bandwidth** | N/A *(colocated interference)* | `614.4 GB/s` *(14× 400G rails)* | **`131.8 GB/s` (`-78.5%` vs. `GQA-8 FP8`)** |
| **`P99 TTFT` (SLA `≤650 ms`)** | `2,940.0 ms` ❌ | `610.0 ms` ✅ | **`310.0 ms` ✅ (`9.48×` faster)** |
| **`P99 TPOT` (SLA `≤22 ms`)** | `68.4 ms` ❌ | `21.2 ms` ✅ | **`14.6 ms` ✅ (`4.68×` faster)** |
| **Joint `SLA Goodput`** | `48.5%` | `94.6%` | **`99.6%` (`+51.1 pts`)** |
| **`64K` Needle Recall (`NIAH`)** | `97.8%` | `97.5%` | **`97.6%` (`MLA`) / `97.1%` (`3:1 Hybrid`)** |
| **3-Year Total TCO** | `$6,263,424` | `$3,653,664` | **`$1,826,832` (Saves `$4,436,592` over 3 years)** |
| **Cost per `1M Goodput Tokens`** | `$0.482 / 1M Tok` | `$0.218 / 1M Tok` | **`$0.104 / 1M Goodput Tokens` (`-78.4%`)** |

---

## ✅ Pre-Production Architect Checklist

- [ ] **Match Attention Architecture to Context Tier**: Use `GQA-8 FP8` (`160 KiB/tok`) for general `<16K` workloads; standardize on **`DeepSeek MLA FP8` (`34.3 KiB/tok`)** for `32K–128K` exact multi-hop RAG/coding; deploy **`3:1 Hybrid Linear/Mamba-2 + GQA-8`** for `128K–1M` streaming summarization and agent trajectories (never deploy `0%-attention` pure SSMs on exact-retrieval tasks).
- [ ] **Verify Weight-Absorbed `FlashMLA` Execution**: Ensure `vLLM V1 / SGLang` runs weight-absorbed latent decoding (`576` bytes/layer/tok) rather than materializing uncompressed `128`-head K/V tensors in HBM.
- [ ] **Enable Hybrid Mamba-State + Paged-KV Manager**: Configure combined recurrent-state snapshotting (`18 MiB/seq`) alongside `PagedAttention` blocks when prefix caching is active on `3:1 Hybrid` models.
