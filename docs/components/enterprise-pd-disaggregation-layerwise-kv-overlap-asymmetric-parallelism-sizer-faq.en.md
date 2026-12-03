# Enterprise LLM `PD Disaggregation` Layer-Wise `KV Cache` Streaming Overlap, Asymmetric Parallelism (`Prefill TP×DP` vs. `Decode Attention DP × Wide-EP + MTP`), and 4-Stack (`Mooncake / Dynamo / vLLM V1 / SGLang`) Selection & Sizing Guide (`#741`)

> **Language / 语言**: [简体中文](./enterprise-pd-disaggregation-layerwise-kv-overlap-asymmetric-parallelism-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/pd-disaggregation-layerwise-kv-asymmetric-parallelism-lab.html) · [🧮 Interactive HTML Sizer](../reports/enterprise-pd-disaggregation-layerwise-kv-overlap-asymmetric-parallelism-sizer.html) · [🃏 7-Card 4:5 Visual Deck](../reports/enterprise-pd-disaggregation-layerwise-kv-overlap-asymmetric-parallelism-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_pd_disaggregation_layerwise_kv_overlap_asymmetric_parallelism_sizer/run.py)

![PD Disaggregation Layer-Wise KV Overlap & Asymmetric Parallelism Summary](../../assets/svg/enterprise-pd-disaggregation-layerwise-kv-overlap-asymmetric-parallelism-sizer-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

When sizing an enterprise AI platform serving **long-context RAG and multi-step tool-use Agents (`240 QPS` peak, average input $L_{\text{in}} = 24,576$ tokens with a `65%` shared prefix hit rate $\implies 8,602$ uncached delta tokens, average output $L_{\text{out}} = 640$ tokens, SLA: $\text{P99 TTFT} \le 450\text{ ms}$ and $\text{P99 TPOT} \le 16.0\text{ ms}$)**, Cloud & AI Solution Architects face a fundamental hardware physics conflict: **Prefill is strictly compute-bound ($>280\text{ FLOPs/Byte}$), whereas Decode is strictly HBM-bandwidth-bound ($<18\text{ FLOPs/Byte}$)**.

1. **Why Colocated Continuous Batching + Chunked Prefill Fails Under Long-Context Concurrency**:
   - Even when slicing `8,602` uncached input tokens into `2,048`-token chunks piggybacked onto active Decode batches, each chunk injects a `~48 ms` compute stall into in-flight streaming responses, spiking **`P99 ITL/TPOT` to `64.5 ms` (`4.03×` above the `16 ms` SLA)** and dropping **`SLA Goodput` to `51.2%`** even on `88× H200` GPUs.
   - Colocation also forces Prefill and Decode to share an identical parallelism layout (`TP=8`), wasting Prefill MFU while subjecting Decode to heavy cross-GPU collective overhead.
2. **The Production Reference Architecture: Asymmetric `PD Disaggregation` (`Prefill TP=2/4 × DP` + `Decode Attention DP × Wide-EP + Native MTP`) + `NIXL / Mooncake` Layer-Wise `KV` Streaming Overlap (`88%` Hidden) + `1.8s` `Flex` Role Flipping**:
   - **Layer-Wise Non-Blocking RDMA Overlap**: Rather than waiting for all `61` layers to finish Prefill before copying KV (`5.85 ms` serialized stall), Layer $l$'s KV blocks are streamed over `400G GPUDirect RDMA` immediately upon layer completion while Tensor Cores compute Layer $l+1$. This hides **`88.0%`** of transfer time and leaves only **`0.70 ms` of exposed KV handoff latency (`T_kv_exposed`)**!
   - **Paired with `DeepSeek MLA FP8` (`34.31 KiB/tok` vs. `160 KiB/tok` for `GQA-8 FP8`)**: Slashes cluster-wide incremental KV RDMA traffic at `240 QPS` from `630.0 GB/s` (`GQA-8 BF16`) and `315.0 GB/s` (`GQA-8 FP8`) down to **`67.5 GB/s` (`-78.6%`)**.
   - **End-to-End Fleet & 3-Year TCO Impact**: Compresses the cluster from `88× H200` down to **`32× H200` (`12P + 4 Flex + 16D`, `-63.6%` GPUs)**, accelerates `P99 TTFT` by **`6.24×` (`2,120 → 340 ms`)** and `P99 TPOT` by **`4.48×` (`64.5 → 14.4 ms`)**, lifts `SLA Goodput` to **`99.5%`**, and reduces 3-year TCO by **`63.6%` (`$5.74M → $2.09M`, saving `$3.65M` at `$0.048 / 1M Goodput Tokens`)**.

---

## 🔍 2. Core Architect Q&A & Whiteboard Formulas

### Q1: How Do You Hand-Calculate Cross-Node `PD` `KV Cache` Bandwidth and Prove It Won't Bottleneck `TTFT`?

For each request with $L_{\text{in}} = 24,576$ tokens and prefix cache hit rate $h = 0.65$, only the uncached suffix $L_{\text{delta}} = L_{\text{in}}(1 - h) = 8,602$ tokens must be computed and transferred from the Prefill node to the Decode node:
$$V_{\text{KV\_req}} = L_{\text{delta}} \times \text{Bytes/tok}_{\text{KV}}, \qquad BW_{\text{cluster}} = \text{QPS} \times V_{\text{KV\_req}}$$
- **`GQA-8 BF16` (`320 KiB/tok`)**: $V_{\text{KV\_req}} = \mathbf{2.625\text{ GiB/req}} \implies BW_{\text{cluster}} = \mathbf{630.0\text{ GB/s}}$ (saturates `14` `400G RDMA` NICs).
- **`GQA-8 FP8` (`160 KiB/tok`)**: $V_{\text{KV\_req}} = \mathbf{1.313\text{ GiB/req}} \implies BW_{\text{cluster}} = \mathbf{315.0\text{ GB/s}}$.
- **`DeepSeek MLA FP8` (`34.3125 KiB/tok`)**: $V_{\text{KV\_req}} = \mathbf{0.2815\text{ GiB/req (288.3 MiB)}} \implies BW_{\text{cluster}} = \mathbf{67.5\text{ GB/s}}$ (`-78.6%` vs. `GQA-8 FP8`).
- **Layer-Wise Streaming Overlap (`88.0%` hidden)**: On a single `400G RDMA` rail (`48.2 GB/s` goodput), serialized transfer of `288.3 MiB` takes `5.85 ms`, but overlapping each layer's DMA write with the next layer's GEMM leaves only:
  $$T_{\text{KV\_exposed}} = (1 - 0.88) \times 5.85\text{ ms} = \mathbf{0.70\text{ ms}}$$

---

### Q2: How Should `TP / PP / DP / EP` and Speculative Decoding (`MTP / EAGLE-3`) Be Combined for Dense (`70B/405B`) vs. Sparse MoE (`671B`)?

| Parallelism / Acceleration | Metric Improved | Collective Primitive & Frequency | Fabric Constraint | Dense (`70B / 405B`) Best Practice | Sparse MoE (`671B`, `37B` Active) Best Practice |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tensor Parallelism (`TP`)** | Lowers single-stream `TTFT` & `TPOT` | `2× AllReduce` per layer (`160/token`) | **Lock inside intra-node `NVLink` or `NVL72 MNNVL` (never cross-node RDMA)** | `70B FP8`: `TP=2/4`<br>`405B FP8`: `TP=8` | **Prefill**: `TP=4 × DP`<br>**Decode**: Replace cross-node TP with `Attention DP` |
| **Pipeline Parallelism (`PP`)** | Fits multi-node weights with minimal bandwidth | Point-to-point `Send/Recv` at stage boundaries | Works over `100G–400G RDMA` or campus DCI | Use only when single-node HBM is insufficient (`80GB H100` on `405B`) | Avoid in low-latency online Decode due to micro-batch bubbles |
| **Attention Data Parallelism (`DP`)** | Scales total `QPS/TPS` with zero intra-layer sync | Zero attention collectives; KV-aware routing | Standard RDMA when paired with MoE `EP` | Scale out independent `TP=2/4` replicas | **Core Decode Engine**: Each GPU runs independent `Attention DP` on local `MLA KV` |
| **Expert Parallelism (`EP`)** | Distributes `671B` experts across `16–72` GPUs | `2× All-to-All` per MoE layer (`116/token`) | Requires **`DeepEP` pure-GPU `IBGDA` + dual-batch overlap + `EPLB`** | N/A | **`Attention DP=16 × Wide-EP=16`** (`2×8 H200`) or `EP=32/72` |
| **Speculative Decoding (`MTP / EAGLE-3`)** | Cuts `TPOT` by `1.8×–2.4×` at low/medium batch | Verifies `k=3–4` draft tokens in one weight read | `+2%–5%` HBM for draft head (`14B MTP`) | Enable `EAGLE-3` for $B_{\text{local}} \le 32$; auto-disable at $B_{\text{local}} > 48$ | Enable native **`MTP` ($1.82\text{ tok/step}$)** to cut `P99 TPOT` from `24.8 ms` to **`14.4 ms`** |

---

## 📊 3. Quantitative 4-Architecture Evaluation Matrix (`240 QPS @ 24K Input`)

| Metric | 1. Naive Colocated Baseline<br>(`Chunked Prefill TP=8`) | 2. `vLLM V1 + LMCache`<br>Standard PD (`GQA-8 FP8`) | 3. `TRT-LLM + NVIDIA Dynamo`<br>Elastic PD (`GQA-8 FP8`) | 4. `SGLang / Dynamo + Mooncake`<br>**Asymmetric PD + `MLA` Overlap + `MTP` (`#741`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Incremental KV per Request** | N/A *(same-GPU contention)* | `1.313 GiB` | `1.313 GiB` | **`0.2815 GiB` (`-78.6%`)** |
| **Exposed Cross-Node KV Latency** | `64.5 ms` Decode stall ❌ | `8.40 ms` | `3.20 ms` | **`0.70 ms` (`88.0%` layer-wise overlap)** |
| **Total `H200 (141GB)` Fleet** | `88× H200` | `52× H200` (`24P+28D`) | `44× H200` (`18P+4Flex+22D`) | **`32× H200` (`12P+4Flex+16D`, `-63.6%`)** |
| **`P99 TTFT` (SLA `≤450 ms`)** | `2,120.0 ms` ❌ | `425.0 ms` ✅ | `380.0 ms` ✅ | **`340.0 ms` ✅ (`6.24×` faster)** |
| **`P99 TPOT / ITL` (SLA `≤16 ms`)** | `64.5 ms` ❌ | `15.8 ms` ✅ | `15.1 ms` ✅ | **`14.4 ms` ✅ (`4.48×` faster)** |
| **Dual-SLA `Goodput` Rate** | `51.2%` | `95.4%` | `98.2%` | **`99.5%` (`+48.3 pts`)** |
| **3-Year Total Cost (`3-Yr TCO`)** | `$5,741,472` | `$3,392,688` | `$2,870,736` | **`$2,087,808` (Saves `$3,653,664 / -63.6%`)** |
| **Effective `$/1M Goodput Tokens`** | `$0.258 / 1M` | `$0.082 / 1M` | `$0.068 / 1M` | **`$0.048 / 1M` (`5.38×` lower)** |

---

## ✅ 4. Pre-Production Architect Checklist

- [ ] **Keep Colocated Serving when `<16 GPUs` or without `>=100G RDMA`**: Only enable cross-node PD disaggregation when backed by `100G–400G GPUDirect RDMA`.
- [ ] **Enable Layer-Wise Non-Blocking KV Push (`NIXL / Mooncake`)**: Overlap Layer $l$ RDMA DMA transfers with Layer $l+1$ Prefill compute so exposed KV handoff stays `<1.5 ms`.
- [ ] **Decouple Prefill and Decode Parallelism**: Run compact `TP=2/4 × DP` on Prefill nodes for maximum compute MFU, and `Attention DP × Wide-EP + MTP` on Decode nodes for minimum HBM bandwidth stall.
- [ ] **Gate Speculative Decoding (`MTP / EAGLE-3`) at `B_local = 48`**: Enjoy `1.8×–2.2×` lower `TPOT` at interactive concurrency while preventing verification FLOPs from throttling high-batch throughput.
