# Enterprise LLM Parallelism (`TP / PP / Attention DP / Expert EP`) & Inference Acceleration (`Speculative Decoding / Prefix Caching / FP8-NVFP4`) Golden Selection Matrix for Dense (`70B/405B`) & MoE (`DeepSeek 671B`) (`#912`)

> 🌐 **Language**: **[简体中文 (`enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-faq.md`)](enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#527`)**: **[Open TP/PP/DP/EP Parallelism & Acceleration Golden Matrix Interactive H5 Lab](../h5/dense-moe-tp-pp-dp-ep-parallelism-912-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-sizer.html](../reports/enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-cards.html](../reports/enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-cards.html)**
> 🔗 **Related Deep Dives**: [PD Disaggregation & KV RDMA Sizer (`#911`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-faq.en.md) · [MoE EPLB Load Balancing (`#846`)](enterprise-moe-eplb-dynamic-expert-load-balancing-deepep-straggler-sizer-faq.en.md) · [H5 Academy Chapter 05](../h5-academy/05-parallelism-acceleration.html)

![Enterprise LLM Parallelism & Acceleration Matrix Summary](../../assets/svg/enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **The Four Parallelism Dimensions (`TP`, `PP`, `DP`, `EP`) & Their Communication Boundaries**:
   - **Tensor Parallelism (`TP`)**: Shards weight matrices within each layer to reduce **single-request latency (`TTFT` & `TPOT`)** and pool HBM bandwidth, but requires **$2 \times L$ `All-Reduce` barriers per token** (`160` syncs/token on an 80-layer model). **Golden Rule: Confine `TP <= 8` strictly inside an intra-node `NVLink/NVSwitch` domain (or `NVL72` rack copper spine). Stretching `TP=16` across RoCEv2/IB nodes inflates `TPOT` `3.94×` (`11.8 ms → 46.5 ms`)!**
   - **Pipeline Parallelism (`PP`)**: Shards contiguous layer blocks across nodes with minimal point-to-point activation traffic (`98%` less network data than TP), but does **not** reduce single-stream latency and introduces pipeline bubbles unless micro-batches are large. Use only when a Dense model (`405B BF16`) exceeds single-node HBM (`TP=8 × PP=2`).
   - **Data Parallelism (`DP` / `Attention DP`)**: Replicates model instances (or replicates lightweight `MLA Attention` across GPUs in MoE) with **zero inter-GPU inference communication**, scaling QPS linearly.
   - **Expert Parallelism (`EP`)**: The mandatory strategy for sparse MoE (`DeepSeek-V3/R1 671B`). Keeps whole routed experts intact on each GPU while overlapping cross-node `All-to-All` dispatch/combine via **`DeepEP` dual-microbatch ping-pong scheduling + `EPLB` redundant hot-expert placement**, boosting MoE per-GPU throughput **`4.48×` (`420 → 1,880 tok/s/GPU`)**.
2. **Two Critical Crossover Points in Inference Acceleration**:
   - **Quantization Crossover (`Batch = 24`)**: Weight-only `W4A16 AWQ` saves memory at low batch (`B <= 24`), but at **`Batch > 24`** on-the-fly FP16 dequantization makes it **`24%` slower** than native hardware **`W8A8 Block-FP8` / `Blackwell NVFP4`**.
   - **Speculative Decoding Crossover (`Batch = 48`)**: Native `MTP` / `EAGLE-3` cuts `TPOT` `1.8×–2.5×` at `Batch <= 48`, but must automatically bypass above **`Batch > 48`** when Tensor Cores saturate.
   - **3-Year TCO Impact (`600 QPS`)**: Replaces `96× H200` (`$6.91M`) under naive cross-node `TP=16` with **`32× H200` (`$2.30M`, saving `64 GPUs / -66.7%` and `$4.61M`)**.

| Parallelism / Acceleration | Primary Bottleneck Solved | User Metric Improved | Communication / Compute Cost | Production SA Golden Rule |
| :--- | :--- | :--- | :--- | :--- |
| **`TP` (Tensor Parallel)** | Single-GPU VRAM & HBM bandwidth | Cuts **`TTFT` & `TPOT`** | **$2L$ `All-Reduce` per token** | **Lock `TP <= 8` inside NVLink**; never cross Ethernet/IB |
| **`PP` (Pipeline Parallel)** | Multi-node Dense model capacity | Capacity only (no latency cut) | 1 P2P send/stage + **pipeline bubble** | Use only when Dense weights exceed 1 node (`TP=8 × PP=2`) |
| **`DP` (Data / Attention DP)** | Cluster QPS scaling | Linearly scales **`TPS / QPS`** | **0 communication** | Default scaling axis; always use `Attention DP` for MLA MoE |
| **`EP` (Expert Parallel)** | Sparse MoE (`671B` total / `37B` active) | Lifts **MoE `TPS/GPU` `4.48×`** | **$2L$ `All-to-All`** | Pair with **`DeepEP` dual-microbatch overlap + `EPLB`** |
| **`Speculative` (`MTP`/`EAGLE-3`)** | Memory-bound Decode latency | Cuts **`TPOT` `1.8×–2.5×`** | Verifies $K=2\text{–}4$ draft tokens/step | **Enable at `Batch <= 48`; auto-disable at `Batch > 48`** |
| **`Block-FP8 / NVFP4`** | Weight/KV memory & compute roof | Cuts **VRAM, `TTFT` & `TPOT`** | Negligible (`99.8%` accuracy) | **Default for `Batch > 24`** (beats `W4A16` by `+24%` throughput) |

---

## ✅ 2. Pre-Production Checklist

- [ ] **Confine `TP <= 8` within intra-node NVLink**; scale across nodes with `DP` (for `70B/405B-FP8`) or `Attention DP × Expert EP` (for `671B MoE`);
- [ ] **Standardize on `Block-FP8` (Hopper/MI300X) or `NVFP4` (Blackwell)** for high-concurrency production pools (`Batch > 24`);
- [ ] **Configure dynamic batch cutoff (`Batch = 48`) for `MTP / EAGLE-3` speculative decoding**.
