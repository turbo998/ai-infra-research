# Enterprise GPU Capacity Sizer "Three-Watermark" Bible: VRAM Capacity (`Weights + MHA/GQA/MLA KV Cache + Runtime`), HBM Bandwidth Minimum `TPOT` & Compute `Roofline` Sizer (`#914`)

> 🌐 **Language**: **[简体中文 (`enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq.md`)](enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#529`)**: **[Open Three-Watermark GPU Capacity Sizer, MHA/GQA/MLA Waterfall & Roofline H5 Lab](../h5/gpu-capacity-three-watermarks-roofline-914-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-sizer.html](../reports/enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-cards.html](../reports/enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-cards.html)**
> 🔗 **Related Deep Dives**: [PD Disaggregation & KV RDMA Sizer (`#911`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-faq.en.md) · [TP/PP/DP/EP Parallelism (`#912`)](enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-faq.en.md) · [H5 Academy Chapter 03](../h5-academy/03-gpu-sizing.html)

![Enterprise GPU Capacity Sizer Three-Watermark Bible Summary](../../assets/svg/enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

Every production LLM capacity plan is governed by the **Three-Watermark Sizing Equation**:
$$\boxed{N_{\text{GPU}} = \max\left( N_{\text{VRAM}},\ N_{\text{BW}},\ N_{\text{Compute}} \right)}$$

1. **Watermark ① — VRAM Capacity (`N_VRAM`: Can It Fit Weights + Active KV Cache + Runtime Headroom?)**:
   - $M_{\text{total}} = M_{\text{weights}} + B_{\text{active}} \times S_{\text{seq}} \times \text{BytesPerToken}_{\text{KV}} + M_{\text{runtime}} \le 0.88 \times N_{\text{VRAM}} \times M_{\text{GPU}}$.
   - **74.6× KV Cache Gap Across Attention Architectures**: Legacy **`MHA` (`Llama-2-70B FP16`)** consumes **`2,621.4 KB/tok`** (`42.9 GB` per `16K` request); **`GQA-8` (`Llama-3.3-70B FP8`)** drops `16×` to **`163.84 KB/tok`** (`2.68 GB` per `16K`); **`DeepSeek MLA` (`671B FP8`)** compresses another `4.66×` to **`35.14 KB/tok`** (`0.58 GB` per `16K`).
2. **Watermark ② — HBM Memory Bandwidth (`N_BW`: Can It Meet Target Single-Stream `TPOT`?)**:
   - $\text{TPOT}_{\text{min}} \approx \frac{P_{\text{active}} \times \text{Bytes}_w + M_{\text{KV\_batch}}}{N_{\text{TP}} \times \text{BW}_{\text{HBM}} \times \eta_{\text{bw}}} + T_{\text{comm\_TP}}$.
   - **MoE Dual-Parameter Rule**: Sparse MoE (`DeepSeek 671B`) requires **total parameters (`671B`)** for Watermark ① (VRAM), but reads only **active parameters (`37B`)** per token for Watermark ② (Decode bandwidth) and Watermark ③ (FLOPs).
3. **Watermark ③ — Compute & QPS Throughput (`N_Compute`: Can It Sustain Peak `QPS` Without Queueing?)**:
   - At `500 QPS @ 8K in / 512 out` (`70B`), combining **`Block-FP8 weights + FP8 GQA-8 KV + 75% Prefix Cache + TP=4 NVLink`** yields $\max(N_{\text{VRAM}}=24,\ N_{\text{BW}}=4,\ N_{\text{Compute}}=28) = \mathbf{28\times\text{H200}}$ (`$2.02M` 3-year TCO, saving **`60× H200 / -$4.32M / -68.2%`** vs. `88× H200` naive BF16 sizing).

| Core Metric (`500 QPS @ 8K in / 512 out` · `70B`) | ⛔ Naive BF16 Weights + FP16 KV (0% Prefix Hit) | ⚠️ Weights-Only Sizing (`1× H100 80GB`) | ✅ **Three-Watermark `Block-FP8 + FP8 GQA-8 + 75% Prefix + TP=4`** | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **KV Cache Footprint Per Token** | `327.7 KB/tok` (`MHA`: `2,621 KB`) | `163.8 KB/tok` (only `4GB` free VRAM) | **`163.8 KB/tok` (`DeepSeek MLA`: `35.1 KB/tok`)** | **`2×–74.6×` KV compression** |
| **Watermark ①: VRAM Capacity (`N_VRAM`)** | `88× H200` | Immediate OOM at `B > 2` | **`24× H200` (with `12%` anti-preemption headroom)** | **`-72.7%` VRAM reduction** |
| **Watermark ②: Achieved `TPOT` (SLO `<= 12ms`)** | `18.6 ms` | `24.7 ms` (breaches SLO) | **`9.4 ms` (`TP=4` pools `19.2 TB/s` HBM3e)** | **`106.4 tok/s` per stream** |
| **Watermark ③: Final Fleet (`max(24, 4, 28)`)** | `88× H200` (`$6.34M`) | Unbounded queue | **`28× H200` (`$2.02M` 3-Year TCO)** | **Saves `60 GPUs (-68.2%)` & `$4.32M`** |

---

## ✅ 2. Pre-Production Checklist

- [ ] **Always evaluate `max(N_VRAM, N_BW, N_Compute)`** and align total GPUs to integer multiples of replica `TP` degree;
- [ ] **Use `P_total` for MoE VRAM sizing and `P_active` for MoE Decode bandwidth / Prefill FLOPs**;
- [ ] **Enable `FP8 KV Cache` and cap PagedAttention allocation at `88%–90%` HBM** to prevent preemption stalls.
