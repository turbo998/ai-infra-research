# 🏆 Milestone #670: Cloud & AI Solution Architect's 12 Golden Back-of-the-Envelope Formulas & 30-Minute Executive BoM/TCO Sizing Atlas (`#623–#670` Synthesis)

> **Language / 语言**: [简体中文](./enterprise-milestone-670-sa-12formula-sizing-atlas-faq.md) | **English**  
> **Architecture Layer**: L0–L9 Full-Stack Executive Sizing Reference · Milestone #670 (Synthesizing **672 Bilingual Architecture Guides**, **283 Interactive H5 Labs**, and **1,333 HTML Sizers & 7-Card Visual Decks**)  
> **Companion Assets**: [📱 Interactive H5 Study Lab (`milestone-670-sa-12formula-sizing-atlas-lab.html`)](../h5/milestone-670-sa-12formula-sizing-atlas-lab.html) · [🧮 HTML Interactive Sizer](../reports/enterprise-milestone-670-sa-12formula-sizing-atlas.html) · [🃏 7-Card 4:5 Visual Deck](../reports/enterprise-milestone-670-sa-12formula-sizing-atlas-cards.html) · [🐍 Reproducible Python Model (`run.py`)](../../experiments/enterprise_milestone_670_sa_12formula_sizing_atlas/run.py)

![Milestone #670 Cloud & AI SA 12 Golden Formulas & 30-Minute Executive Sizing Atlas](../../assets/svg/enterprise-milestone-670-sa-12formula-sizing-atlas-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Takeaway: Why 12 Formulas Cut GPU Fleet Size by 71.4% and Save $7.02M Over 3 Years)

In enterprise AI platform RFPs, architecture review boards, and executive TCO defenses, a senior **Cloud & AI Solution Architect (SA)** differentiates themselves not by reciting low-level framework internals, but by **deriving an end-to-end, audit-proof Bill of Materials (BoM) in 30 minutes at the whiteboard using 12 Golden Back-of-the-Envelope Formulas**—translating business QPS, context length distribution, and P99 SLAs directly into GPU counts, parallelism topology (`TP/PP/DP/EP/2D-USP`), Prefill-Decode (`PD`) disaggregation ratios, lossless RDMA switch/transceiver counts, Cloud PTU vs. Self-Hosted break-even points, and data center `di/dt` power/liquid cooling envelopes.

| Architecture Proposal (`60 QPS` Flagship Blended Enterprise RFP = `45 QPS` 16K RAG + `10 QPS` 128K Long-Doc + `5 QPS` CUA, `58.6M TPM`) | Fleet Size (`H200 GPUs`) | P99 `TTFT` | P99 `TPOT` | Effective Cluster `Goodput` | 3-Year Total Cost (`3-Yr TCO`) | Executive Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Option A: Naive Vendor Hardware-Heavy Proposal** (`BF16 Colocated TP=8`, No PD, No 2D USP, No Prefix Cache) | `112× H200` (14 Nodes) | `14.80 s` ❌ | `68.5 ms` ❌ | `41.2%` | **`$8,960,000`** | ❌ **Oversized & Fails SLA**: Buys `80` excess GPUs yet stalls on 128K prompts |
| **Option B: 100% Public Cloud Serverless PAYGO API** (Zero CapEx, Metered Per-Token Billing) | `0` (Managed) | `4.20 s` ❌ | `34.0 ms` ⚠️ | `78.5%` | **`$7,420,000`** | ❌ **Runaway OpEx**: `58.6M TPM` exceeds PAYGO break-even by `2.1×` |
| **Option C: Cloud Provisioned PTU Base (`38 QPS`) + Serverless Burst (`22 QPS`)** | `56× H200` Equiv. | `2.15 s` ✅ | `24.0 ms` ✅ | `91.4%` | **`$4,180,000`** | ⚠️ **Managed Hybrid Baseline**: Ideal when no dedicated K8s/RDMA SRE team exists |
| **Option D: SA 12-Formula Optimized Blueprint (`FP8 PD 2P:2D + 2D USP + 70% Prefix + Spot Prefill + L2A DLC`)** | **`32× H200` (4 Nodes)** | **`1.18 s` ✅ (`12.54×` faster)** | **`14.6 ms` ✅ (`4.69×` faster)** | **`98.6%`** | **`$1,940,000`** | ✅ **Recommended Reference**: **`-71.4%`** GPUs and **`$7,020,000` (`4.62×`)** 3-Yr savings |

---

## 2. The 12 Golden Back-of-the-Envelope Formulas for Cloud & AI Solution Architects

### Domain I: GPU Capacity & 3-Watermark Sizing (Formulas F01–F03)

1. **Formula F01 — Watermark 1 (Total VRAM Capacity & Per-Token KV Footprint)**:
   $$\text{VRAM}_{\text{total}} = W_{\text{model}} + B_{\text{conc}} \cdot S_{\text{seq}} \cdot \text{KV}_{\text{byte/tok}} + \text{VRAM}_{\text{act+sys}} \le 0.90 \cdot N_{\text{GPU}} \cdot \text{VRAM}_{\text{GPU}}$$
   - **SA Reference Anchors**:
     - Legacy `MHA` (80L, $H_{kv}=64$, BF16): **`327,680 B/tok` (`~320 KB/tok`)**;
     - `Llama-3.1-70B GQA` (80L, $H_{kv}=8$): **`131,072 B/tok`** in BF16 vs. **`65,536 B/tok` (`64 KB/tok`)** in `FP8 KV`;
     - `DeepSeek-V3/R1 671B MLA` (61L, $d_c+d_R=576$): **`70,272 B/tok`** in BF16 vs. **`35,136 B/tok` (`34.3 KB/tok`)** in `FP8 MLA KV`.
2. **Formula F02 — Watermark 2 (HBM Memory-Bandwidth Floor TPOT)**:
   $$\text{TPOT}_{\min} = \frac{W_{\text{active}} + B_{\text{batch}} \cdot S_{\text{ctx}} \cdot \text{KV}_{\text{byte/tok}}}{\eta_{\text{HBM}} \cdot \text{TP} \cdot \text{BW}_{\text{HBM}}} + T_{\text{comm}}(\text{TP/EP})$$
   - **SA Reference Anchor**: Autoregressive decode has an arithmetic intensity of `1–4 FLOPs/Byte` and is strictly HBM-bandwidth-bound (`4.8 TB/s` per H200, $\eta_{\text{HBM}} \approx 0.72$). Because `DeepSeek-671B FP8` activates only `37B` parameters (`37 GB`) per token, an 8-GPU H200 node achieves **`14.6 ms` P99 TPOT**.
3. **Formula F03 — Watermark 3 (Prefill Compute & `128K–1M` 2D Hybrid USP Long-Context TTFT)**:
   $$\text{TTFT}(S) = \frac{2 \cdot P_{\text{active}} \cdot S_{\text{eff}} + 2 \cdot L \cdot d_{\text{model}} \cdot S_{\text{eff}}^2}{\eta_{\text{MFU}} \cdot N_{\text{prefill}} \cdot \text{FLOPS}_{\text{GPU}}} + T_{\text{AllToAll}}(\text{Ulysses}) + T_{\text{Overlap}}(\text{ZigZag-Ring})$$
   - **SA Reference Anchor**: For $S \ge 128\text{K}$, quadratic attention dominates and GQA models ($H_{kv}=8$) suffer `4×` KV replication if `Ulysses > 8`. Combining **Intra-Node NVLink `Ulysses=8` × Inter-Node RDMA `ZigZag-Ring=4`** cuts `256K TTFT` by **`15.35×` (`28.40s → 1.85s`)** with zero KV replication (`#669`).

---

### Domain II: Inference Architecture, PD Disaggregation & Token Economics (Formulas F04–F06)

4. **Formula F04 — PD Disaggregation Boundary & GPUDirect RDMA KV Transfer Bandwidth**:
   $$\text{BW}_{\text{KV,RDMA}} = \lambda_{\text{QPS}} \cdot (1 - \alpha_{\text{prefix}}) \cdot S_{\text{in}} \cdot \text{KV}_{\text{byte/tok}}, \quad \frac{N_P}{N_D} = \frac{\lambda_{\text{QPS}} \cdot T_{\text{prefill}}(S_{\text{eff}})}{\lambda_{\text{QPS}} \cdot O_{\text{out}} \cdot \text{TPOT}_{\text{target}} / B_{\text{decode}}}$$
   - **SA Decision Rule**: Keep **Colocated + Chunked Prefill** when `<= 8 GPUs`, prompts `< 2K`, or no RDMA fabric exists. Disaggregate into dedicated Prefill/Decode pools over `400G/800G GPUDirect RDMA` when **`>= 16 GPUs`, prompts `>= 4K`, `I:O >= 8:1`, and `P99 TPOT <= 25ms`** (`#297`, `#623`).
5. **Formula F05 — Speculative Decoding / MTP Speedup & Batch Ridge Point**:
   $$\text{Speedup}_{\text{MTP}} = \frac{1 + \sum_{i=1}^k \alpha^i}{1 + c_{\text{verify}}(k, B_{\text{batch}})}, \quad \text{Valid for } B_{\text{batch}} \le B_{\text{ridge}} \approx 32\text{–}48$$
   - **SA Reference Anchor**: `DeepSeek MTP (k=2, \alpha=0.82)` delivers **`1.78×`** lower TPOT at $B \le 24$, but must be dynamically bypassed when $B > 48$ enters the compute-bound regime (`#626`, `#644`).
6. **Formula F06 — Prefix Caching Effective Context & LazyGraphRAG Indexing Economics**:
   $$S_{\text{eff}} = (1 - \alpha_{\text{cache}}) \cdot S_{\text{shared}} + S_{\text{user}}, \quad C_{\text{index}}(\text{LazyGraphRAG}) = 0.0089 \cdot C_{\text{index}}(\text{Full GraphRAG})$$
   - **SA Reference Anchor**: Prefix-affinity routing at `70%` cache hit rate reduces Prefill FLOPs by `58%`; an `82/18` Hybrid Vector + `LazyGraphRAG` router slashes 10M-chunk indexing cost by **`99.1%` (`$18,000 → $160`)** (`#663`).

---

### Domain III: High-Speed AI Networking & Parallelism Collectives (Formulas F07–F09)

7. **Formula F07 — Collective `algbw` vs. `busbw` Conversion (AllReduce vs. AllToAll)**:
   $$\text{busbw}_{\text{AllReduce}} = \text{algbw} \cdot \frac{2(N-1)}{N}, \quad \text{busbw}_{\text{AllToAll}} = \text{algbw} \cdot \frac{N-1}{N}$$
   - **SA Reference Anchor**: At $N=8$ GPUs, `AllReduce` scales by `1.75×` whereas `AllToAll` (used by `Ulysses` SP and MoE `EP`) scales by `0.875×` (`#625`, `#633`).
8. **Formula F08 — Scale-Up NVLink vs. Scale-Out RDMA MoE EP Dispatch Latency**:
   $$T_{\text{EP}} = 2 \cdot \left(L_{\text{fabric}} + \frac{B_{\text{tok}} \cdot K_{\text{top}} \cdot H_{\text{dim}} \cdot b_{\text{quant}}}{\text{BW}_{\text{net}} \cdot \eta_{\text{PFC/ECN}}}\right)$$
   - **SA Reference Anchor**: Intra-node NVSwitch provides `900 GB/s` (`~1.2 μs`), while inter-node 400G RoCEv2/IB provides `50 GB/s` per NIC. Lossless RoCEv2 requires **GPUDirect RDMA + dynamic ECN thresholds + PFC watchdog + Rail-Optimized routing** to prevent `4.5×` tail latency inflation (`#624`, `#641`).
9. **Formula F09 — Rail-Optimized 2-Tier Leaf-Spine Switch & Optical Transceiver BoM**:
   $$P_{\text{leaf}} = 2 \cdot N_{\text{GPU}} \text{ (1:1 Non-Blocking)}, \quad N_{\text{optics}} = 2 \cdot N_{\text{GPU}} \text{ (In-Rack DAC/AOC)} + 2 \cdot N_{\text{GPU}} \text{ (Spine DR4/FR4)}$$
   - **SA Reference Anchor**: A 64-port 400G/800G Rail-Optimized Leaf-Spine fabric scales to `1,024 GPUs` while cutting expensive optical transceivers by **`38%`** via in-rack DAC copper cables (`#641`).

---

### Domain IV: TPM/TPS, Little's Law, Cloud PTU Break-Even & Facilities (Formulas F10–F12)

10. **Formula F10 — Little's Law Concurrency & Cluster `TPM ↔ GPU` Conversion**:
    $$L_{\text{conc}} = \lambda_{\text{QPS}} \cdot \left(\text{TTFT} + O_{\text{out}} \cdot \text{TPOT}\right), \quad \text{TPM}_{\text{cluster}} = 60 \cdot \lambda_{\text{QPS}} \cdot (S_{\text{in}} + O_{\text{out}})$$
    - **SA Reference Anchor**: `60 QPS` blended traffic (`15,767` avg input + `510` avg output tokens) equals **`58.6M TPM` (`976.7K TPS`)** and requires **`L = 198` active KV concurrency slots** at `E2EL = 3.30s` (`#627`, `#649`).
11. **Formula F11 — Serverless PAYGO vs. Cloud PTU vs. Self-Hosted K8s Break-Even Utilization**:
    $$U_{\text{break-even}} = \frac{\text{Cost}_{\text{dedicated/mo}}}{\text{TPS}_{\max} \cdot 3600 \cdot 730 \cdot P_{\text{PAYGO/tok}}}$$
    - **SA Reference Anchor**: Use Serverless PAYGO below **`28%`** average utilization; **Cloud PTU Base + PAYGO Burst** at **`28%–55%`**; and **Self-Hosted On-Demand Decode + MultiKueue 3-AZ Spot Prefill** (`$1.45/hr` effective GPU rate, `-54.7%`) above **`55%`** (`#630`, `#662`).
12. **Formula F12 — AI Data Center `di/dt` Step-Load Smoothing & Liquid Cooling (`L2A / L2L`) Sizing**:
    $$E_{\text{supercap}} = \frac{1}{2} C \left(V_{\max}^2 - V_{\min}^2\right) \ge \Delta P_{\text{step}} \cdot \tau_{\text{ramp}}, \quad Q_{\text{DLC (kW)}} = 4.184 \cdot \dot{V}_{\text{L/s}} \cdot \Delta T_{\text{water}}$$
    - **SA Reference Anchor**: `ORv3 48V Supercapacitors + BESS` compress `15ms` synchronous `AllReduce` power swings from `75.0%` to **`11.5%`** (`0.8%` compute tax), while zero-plumbing **L2A Sidecar CDUs** unlock **`75 kW/rack`** in legacy air-cooled rooms (`#668`).
