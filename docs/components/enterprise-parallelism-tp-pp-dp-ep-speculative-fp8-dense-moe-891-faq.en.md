# Enterprise LLM Inference Parallelism (`TP / PP / Attention-DP / Expert-EP`) Communication Math, 4-Pillar Acceleration (`MTP/EAGLE-3 · Prefix Cache · Block-FP8/NVFP4`) & Dense vs. MoE Selection Guide (`#891`)

> 🌐 **Language**: **[简体中文 (`enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-faq.md`)](enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#506`)**: **[Open TP/PP/DP/EP Parallelism, Speculative Decoding Cutoff & Quantization H5 Lab](../h5/parallelism-tp-pp-dp-ep-speculative-fp8-891-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-sizer.html](../reports/enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-cards.html](../reports/enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-cards.html)**
> 🔗 **Related Deep Dives**: [PD Disaggregation & KV RDMA Math (`#890`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq.en.md) · [InfiniBand vs. RoCEv2 Selection](ib-vs-ethernet-roce-selection-faq.en.md) · [MoE EPLB Dynamic Load Balancing](enterprise-moe-eplb-dynamic-expert-load-balancing-deepep-straggler-sizer-faq.en.md)

![Enterprise Parallelism TP/PP/DP/EP, Speculative Decoding & FP8/NVFP4 Selection Summary](../../assets/svg/enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-faq-summary.svg)

---

## 📌 Executive Summary (3-Minute Takeaways)

1. **Rule 1 (Parallelism Topology): Lock `TP` Inside Intra-Node NVLink; Use `Attention-DP × Expert-EP` for Multi-Node MoE**:
   - **Tensor Parallelism (`TP`)** executes **`2` synchronous `All-Reduce` operations per layer** (`122–160` barriers per token). Crossing node boundaries over RoCEv2/IB (`~150 μs/op`) injects **`18.50 ms/tok`** of pure network stall.
   - For **DeepSeek-V3/R1 671B**, deploying **`Attention-DP=32 × Expert-EP=32` + `DeepEP IBGDA` Two-Microbatch Ping-Pong Overlap** hides `96.2%` of cross-node `All-to-All` latency (`0.52 ms` exposed), boosting per-GPU throughput **`3.16×` (`1,460 → 4,610 tok/s/GPU`)**.
2. **Rule 2 (Speculative Decoding Cutoff): Enable `MTP / EAGLE-3` at $B \le 36$ (`2.38×` Speedup), Auto-Bypass at $B > 36$**:
   - Expected tokens per verification step $E[\tau] = \frac{1-\alpha^{K+1}}{1-\alpha} = 2.86$ at $\alpha=0.82, K=3$. Above `Batch = 36`, verifying $B \times (K+1)$ tokens hits the GPU compute roofline; auto-setting `K=0` above `B=36` prevents throughput regression.
3. **Rule 3 (Quantization Crossover): Prefer `128×128 Block-FP8` (or Blackwell `NVFP4`) Over `W4A16 AWQ` Above `Batch = 24`**:
   - Above `Batch = 24`, native 8-bit Tensor Core execution (`Block-FP8`) outperforms `W4A16` on-the-fly FP16 dequantization by **`24%–38%`** while retaining `99.8%` accuracy.

| Core Decision Metric (`800 QPS` · `DeepSeek 671B` Production Serving) | ⛔ Anti-Pattern: Cross-Node `TP=16` + `W4A16` + Always-On Speculative | ⚠️ Standard Baseline: `TP=8 × PP=2` + `FP8` (No EP/MTP) | ✅ Recommended: `Attention-DP=32 × Expert-EP=32 (DeepEP)` + `Block-FP8` + `B≤36 Adaptive MTP` | Architectural Impact |
| :--- | :--- | :--- | :--- | :--- |
| **Exposed Cross-Node Comm / Token** | `18.50 ms/tok` (`122` All-Reduces) | `1.80 ms/tok` (pipeline bubbles) | **`0.52 ms/tok` (`96.2%` overlapped via DeepEP ping-pong)** | **`-97.2%` comm stall** |
| **Streaming `P99 ITL`** | `34.8 ms` | `15.4 ms` | **`6.4 ms` ($B \le 36$ MTP) / `11.2 ms` (peak load)** | **`3.11×–5.44×` faster** |
| **Per-H200 Compliant Throughput** | `1,460 tok/s/GPU` | `2,240 tok/s/GPU` | **`4,610 tok/s/GPU` (with EPLB hot-expert replication)** | **`3.16×` higher goodput/GPU** |
| **Fleet Size & 3-Year Total TCO** | `112× H200` (**`$8.06M`**) | `72× H200` (`$5.18M`) | **`36× H200` (`$2.59M`)** | **Saves `76× H200` (`-67.9%` / `-$5.47M`)** |

---

## Q1: Parallelism Primitives & Communication Math (`TP` vs. `PP` vs. `DP` vs. `EP`)

| Parallelism Mode | What Is Sharded | Comm Primitive & Frequency per Token | Fabric Requirement | Primary Metric Improved | Key Pitfall |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TP (Tensor Parallelism)** | Attention heads & FFN weight columns/rows | **`2L` `All-Reduce`s** (`122–160` per token) | **Intra-Node NVLink (`900–1,800 GB/s`) Only** | Cuts single-request **TTFT & TPOT** | Fatal latency stall if stretched across slow inter-node links; duplicates KV if $TP > H_{kv}$ |
| **PP (Pipeline Parallelism)** | Contiguous layers across stages | **`P-1` P2P `Send/Recv`s** per microbatch | `100G–400G` RoCEv2/IB | Fits multi-node models without NVLink | Does not reduce single-stream TPOT; introduces pipeline bubbles |
| **Attention-DP** | Replicates Attention weights; shards requests | **`0` communication** inside Attention | Standard fabric | Linearly scales concurrent QPS & preserves full KV heads | Requires MoE architecture where Attention weights are `<5%` of total parameters |
| **Expert-EP** | Distributes $E_{\text{routed}}$ experts across $N_{\text{EP}}$ GPUs | **`2L` `All-to-All`s** (Dispatch + Combine) | `400G/800G` `IBGDA` RDMA or `NVL72` | Scales `671B+` MoE capacity with only `37B` active compute | Requires **DeepEP two-microbatch overlap** + **EPLB** dynamic expert balancing |

---

## Q2: Hand-Calculating Speculative Decoding Speedup & Batch Cutoff ($B_{\text{crit}} = 36$)

$$E[\tau] = \frac{1 - \alpha^{K+1}}{1 - \alpha}, \qquad \text{Speedup}(B, K, \alpha) = \frac{E[\tau]}{\gamma(B, K) + K \cdot c_{\text{draft}}}$$

- At **$B = 8$**, $\alpha = 0.82$, $K = 3$: $E[\tau] = 2.86\text{ tokens/step}$, verification penalty $\gamma(8,3) = 1.08$, draft overhead $3 \times 0.04 = 0.12 \Rightarrow \text{Speedup} = \mathbf{2.38\times}$ (`TPOT` drops from `14.8 ms` to **`6.2 ms`**).
- At **$B > 36$**, $B \times (K+1) > 144$ active tokens saturate Tensor Cores ($\gamma > 2.4$), so dynamic scheduler auto-bypasses draft tokens ($K=0$) to protect peak cluster throughput.

---

## ✅ Production Readiness Checklist

- [ ] **Never stretch `TP` across standard RoCE/IB nodes**: Keep `TP ≤ 8` within a single HGX NVSwitch domain (`TP ≤ H_kv`);
- [ ] **Enable `DeepEP` + `EPLB` on all multi-node MoE Decode pools**: Overlap `All-to-All` via two-microbatch ping-pong and replicate hot experts every 10 minutes;
- [ ] **Configure `speculative_disable_by_batch_size = 36`**: Combine low-concurrency `MTP/EAGLE-3` latency speedup (`2.38×`) with peak-load compute efficiency;
- [ ] **Use `128×128 Block-FP8` (or Blackwell `NVFP4`)** for high-concurrency ($B > 24$) production pools.
