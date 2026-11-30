# Enterprise Speculative Decoding (`EAGLE-3 / Native MTP / Standalone Draft / Prompt Lookup`) Roofline Crossover, Batch-Size Saturation & `PD` Capacity Sizer (`#678`)

> **Language / 语言**: [简体中文](./enterprise-speculative-decoding-eagle3-mtp-roofline-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/speculative-decoding-eagle3-mtp-roofline-sizer-lab.html) · [🧮 Interactive HTML Sizer](../reports/enterprise-speculative-decoding-eagle3-mtp-roofline-sizer.html) · [🃏 7-Card 4:5 Visual Benchmark Deck](../reports/enterprise-speculative-decoding-eagle3-mtp-roofline-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_speculative_decoding_eagle3_mtp_roofline_sizer/run.py) · [Back to Full Catalog](../full-catalog-en.md)

![Enterprise Speculative Decoding EAGLE-3 & MTP Roofline Summary](../../assets/svg/enterprise-speculative-decoding-eagle3-mtp-roofline-faq-summary.svg)

---

## 📌 3-Minute Executive Summary for Solution Architects

When designing inference clusters for interactive IDE code copilots, low-latency agentic tool calling, real-time voice synthesis, or long chain-of-thought reasoning (`DeepSeek-V3/R1`, `Llama-3.3-70B`) with strict **`P99 TPOT <= 10.0 ms` (`>= 100 tokens/s/user`)** SLAs, Cloud & AI Solution Architects frequently hit two costly pitfalls: **(1) enabling a standalone `8B` draft model with static speculative depth ($\gamma=5$) across all load tiers, which causes a `-32%` throughput collapse and degrades `P99 TPOT` to `15.8 ms` when batch size reaches `B = 48`; or (2) brute-force sharding `70B-FP8` across `TP=8` at tiny batch sizes, burning `128× H200` (`$2.13M/yr`) at `6.4%` MFU**. Grounded in first-principles Roofline physics and a `160 QPS` enterprise benchmark (`4,096` input / `512` output tokens), this playbook establishes four quantitative design rules:

1. **Why Standard Autoregressive `TP=2` Physically Cannot Break the `10.0 ms` TPOT Barrier**:
   - `Llama-3.3-70B-Instruct-FP8` occupies `70.6 GB` of weights, or **`35.30 GB/GPU`** on `TP=2` (`2× H200 SXM`, `3.74 TB/s` sustained effective HBM bandwidth). Even at `B = 1`, **reading the weights once takes $35.30\text{ GB} / 3,740\text{ GB/s} = \mathbf{9.44\text{ ms}}$**!
   - At a realistic concurrency of `B = 32`, adding KV Cache reads (`3.15 ms`), `80`-layer `NVLink AllReduce` (`2.88 ms`), and runtime launch overhead (`2.73 ms`) yields **`18.20 ms` per step (`54.9 tok/s/user`)** — violating the `10.0 ms` SLA unless you either over-provision **`TP=8` (`Arch A`, `128× H200`, `$2,130,176/yr`)** or generate multiple accepted tokens per weight read via **Speculative Decoding**.
2. **The Expected Accepted Token Multiplier $\Omega(\alpha, \gamma)$ & Effective TPOT Equation**:
   - With speculative lookahead depth $\gamma$ and mean per-token acceptance probability $\alpha$, each target verification forward pass yields an expected accepted token count of:
     $$\Omega(\alpha, \gamma) = \sum_{i=0}^{\gamma} \alpha^i = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$$
   - And effective per-token latency is:
     $$\text{TPOT}_{\text{spec}}(B, \gamma) = \frac{T_{\text{verify}}\big(B \cdot (\gamma + 1)\big) + \gamma \cdot T_{\text{draft}}(B)}{\Omega(\alpha, \gamma)}$$
   - A **1-Layer `EAGLE-3` / Native `MTP` (`Multi-Token Prediction`) Feature Head** adds only `1.1B` parameters (`0.55 GB/GPU` on `TP=2`), executes each draft step in **`0.52 ms`** (`4.1×` faster than a standalone `8B` draft model's `2.14 ms/step`), and achieves $\alpha = 0.81$ at $\gamma = 4 \implies \Omega(0.81, 4) = \mathbf{3.43\text{ tokens/step}}$. At `B = 16`, `(16.8 ms Verify + 2.08 ms Draft) / 3.43` delivers **`5.5 ms` P50 / `6.8 ms` P99 TPOT (`147.1 tok/s/user`, `2.68×` faster than standard `TP=2`)**!
3. **Why Speculative Decoding Collapses at High Concurrency ($B > B_{\text{crit}}$)**:
   - Speculative decoding converts idle Tensor Core FLOPs into HBM bandwidth savings. On `H200 FP8` (`1,150 TFLOPS` effective medium-M GEMM, `3.74 TB/s` effective HBM bandwidth), the Roofline Ridge Point is:
     $$I_{\text{ridge}} = \frac{1,150\text{ TFLOPS}}{3.74\text{ TB/s}} = \mathbf{307.5\text{ tokens/pass}}$$
   - Once total verified tokens per pass $N_{\text{verify}} = B \times (\gamma + 1)$ approaches $I_{\text{ridge}}$, target verification shifts from **Memory-Bound to Compute-Bound**, and every rejected draft token $(\gamma + 1 - \Omega)$ directly burns scarce Tensor Core FLOPs (`51.2%` wasted FLOPs in `Arch B` at `B = 48`, pushing `P99 TPOT` to **`15.8 ms`** with net throughput crossing below baseline at **`B > 18`**).
4. **Recommended Production Architecture (`Arch D`: `PD-Disaggregated TP=2` + `1-Layer EAGLE-3/MTP` + Dynamic Batch-Aware Controller $\gamma(B)$)**:
   - Disaggregating Prefill (`4× TP=2 = 8 GPUs`) from Decode (`14× TP=2 = 28 GPUs`) prevents compute-bound prefill chunks from polluting decode batches, keeping Decode concurrency at $B \le 16$, while a dynamic controller throttles $\gamma: 4 \to 2 \to 1 \to 0$ at $B = 16 / 32 / 36$. This serves the full `160 QPS` workload on **`36× H200` (`$599,112/yr`)** at **`6.8 ms` P99 TPOT, `195 ms` P99 TTFT, and `99.6%` SLA goodput** — saving **`92× H200` (`-71.88%` GPUs, `$1,531,064/yr`)** compared to `TP=8` over-provisioning!

---

## 🔍 Deep-Dive Architecture Q&A

### Q1: Why Have Single-Layer Feature Heads (`EAGLE-3` / Native `MTP`) Replaced Standalone Small Draft Models (`8B + 70B`) in Production?

| Dimension | Option 1: Standalone Draft (`Llama-3.1-8B` + `70B`) | Option 2: Prompt Lookup / N-Gram Suffix Match | Option 3: `EAGLE-3` / Native `MTP` Feature Head (Recommended) |
| :--- | :--- | :--- | :--- |
| **Mechanism** | Runs a separate `32`-layer `8B` model autoregressively for $\gamma$ steps | Zero-parameter suffix-tree lookup against prompt and recent context | Feeds penultimate target hidden states into a **1-layer lightweight transformer head** |
| **Extra Weight VRAM (`TP=2`)** | **`4.0 GB/GPU`** (+ separate `32`-layer `8B` KV Cache!) | **`0.0 GB`** | **`0.55 GB/GPU`** (`1.1B FP8` sharded across `TP=2`) |
| **Draft Step Latency $T_{\text{draft}}$** | **`2.14 ms/step`** (`10.70 ms` for $\gamma=5$!) | **`0.15 ms/step`** (`0.60 ms` for $\gamma=4$) | **`0.52 ms/step`** (`2.08 ms` for $\gamma=4$) |
| **Blended Acceptance Rate $\alpha$** | `0.695` | `0.540` (`0.72` on code edits, `0.34` on general Q&A) | **`0.810`** (conditioned directly on target hidden states) |
| **Expected Tokens/Step $\Omega(\alpha,\gamma)$** | `2.91 tokens/step` ($\gamma=5$) | `2.07 tokens/step` ($\gamma=4$) | **`3.43 tokens/step`** ($\gamma=4$) |

---

### Q2: How Does Batch Size $B$ Drive the Roofline Crossover Across Decoding Strategies?

| Active Batch Size ($B$) | Verify Tokens ($N_{\text{verify}}, \gamma=4$) | Standard `TP=2` Decode TPOT | Standalone `8B` Draft (Static $\gamma=5$) TPOT | Prompt Lookup ($\gamma=4$) TPOT | `EAGLE-3 / MTP` + Dynamic $\gamma(B)$ TPOT | Active $\gamma(B)$ | Speedup vs. Std `TP=2` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B = 4`** | `20 tokens` | `15.4 ms` | `9.2 ms` | `8.1 ms` | **`4.9 ms` (`204 tok/s`)** | **`γ = 4`** | **`3.14×`** |
| **`B = 16`** | `80 tokens` | `16.6 ms` | `11.4 ms` | `9.6 ms` | **`6.8 ms` (`147 tok/s`)** | **`γ = 4`** | **`2.44×`** |
| **`B = 32`** | `160 tokens` | `18.2 ms` | `13.9 ms` | `11.2 ms` | **`8.4 ms` (`119 tok/s`)** | **`γ = 2`** | **`2.17×`** |
| **`B = 48`** | `240 tokens` | `20.5 ms` | `15.8 ms` | `13.4 ms` | **`9.6 ms` (`104 tok/s`)** | **`γ = 1`** | **`2.14×`** |
| **`B = 64`** | `320 tokens` (> $I_{\text{ridge}}$) | `23.4 ms` | **`26.8 ms` (Regression!)** | `18.9 ms` | **`11.8 ms` (Bypassed at $B>36$)** | **`γ = 0`** | **`1.98×` (with PD)** |

---

## 📊 4-Architecture Quantitative Decision Matrix (`160 QPS`, `Llama-3.3-70B-FP8`, SLA: `P99 TPOT <= 10.0 ms`)

| Metric | Arch A: Standard Autoregressive `TP=8` | Arch B: Standalone `8B` Draft (Static $\gamma=5$) | Arch C: Prompt Lookup / N-Gram ($\gamma=4$) | **Arch D: `PD TP=2` + `EAGLE-3/MTP` Dynamic $\gamma(B)$ (Best)** |
| :--- | :---: | :---: | :---: | :---: |
| **Parallelism & Pooling** | Colocated `TP=8` (`16` pods) | Colocated `TP=2` (`32` pods) | Colocated `TP=2` (`24` pods) | **PD Disaggregated: `4× TP=2` P + `14× TP=2` D** |
| **Draft Mechanism & VRAM** | None (`1.00 tok/step`) | `8B-FP8` (`4.0 GB/GPU`) | Suffix Match (`0.0 GB`) | **`1-Layer 1.1B EAGLE-3/MTP` (`0.55 GB/GPU`)** |
| **Token Acceptance $\alpha$ / $\Omega$** | N/A / `1.00 tok/step` | `69.5%` / `2.91 tok/step` | `54.0%` / `2.07 tok/step` | **`81.0%` / `3.43 tok/step`** |
| **Draft + Verify Step Latency** | `0.0 + 9.4 = 9.4 ms` | `10.7 + 24.9 = 35.6 ms` | `0.6 + 19.2 = 19.8 ms` | **`2.08 + 16.8 = 18.88 ms`** |
| **P50 / P99 TPOT** | `7.8 ms` / `9.4 ms` | `12.1 ms` / **`15.8 ms` ❌** | `9.1 ms` / **`10.8 ms` ⚠️** | **`5.5 ms` / `6.8 ms` ✅ (`2.68×` faster)** |
| **Per-User Streaming Speed** | `106.4 tok/s` | `63.3 tok/s` | `92.6 tok/s` | **`147.1 tok/s`** |
| **P99 TTFT (`4,096` Input)** | `240.0 ms` | `485.0 ms` ❌ | `340.0 ms` | **`195.0 ms` ✅** |
| **Wasted Verification FLOPs** | `0.0%` (`6.4%` MFU) | `51.2%` | `58.4%` | **`24.6%` (Controlled)** |
| **SLA Goodput** | `99.1%` | `61.4%` | `86.2%` | **`99.6%`** |
| **Total `H200 (141GB)` Fleet** | `128 GPUs` | `64 GPUs` | `48 GPUs` | **`36 GPUs` (`-71.88%` vs. Arch A)** |
| **Annual TCO** | `$2,130,176 / yr` | `$1,065,088 / yr` | `$798,816 / yr` | **`$599,112 / yr` (`$1.53M/yr` Saved)** |

---

## ✅ Pre-Production Solution Architect Checklist

- [ ] **Never hardcode static $\gamma \ge 5$ without a batch-size ceiling**: Configure `--speculative-disable-by-batch-size 36` (or adaptive $\gamma(B)$ stepping) so burst concurrency never pushes $B \times (\gamma+1)$ past $I_{\text{ridge}} \approx 308$ tokens.
- [ ] **Adopt 1-layer feature heads (`EAGLE-3` or native `MTP` heads in `DeepSeek-V3/R1`) over standalone draft models**: Keep draft-to-target latency ratio $c_{\text{draft}} < 0.12$ and eliminate dual-model KV Cache fragmentation.
- [ ] **Pair Speculative Decoding with PD Disaggregation**: Isolate compute-bound prefill chunks onto dedicated Prefill nodes so Decode replicas stay in the memory-bound sweet spot ($B \le 16$).
- [ ] **Monitor live acceptance telemetry**: Alert or step down $\gamma$ automatically whenever rolling `spec_decode_draft_acceptance_rate` ($\alpha$) drops below `0.55` or `mean_accepted_length` ($\Omega$) drops below `1.8`.
