# Enterprise Cloud Managed LLM (`Serverless PAYGO` vs. `Provisioned Throughput PTU`) vs. Self-Hosted K8s/AKS GPU Cluster Selection, Exact TPM/TPS Conversion & 3-Year TCO Break-Even Sizer Guide (#791)

> **Language / 语言**: [简体中文](./enterprise-cloud-paygo-vs-ptu-vs-self-hosted-k8s-tpm-tco-breakeven-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/cloud-paygo-vs-ptu-vs-self-hosted-k8s-tpm-tco-breakeven-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-cloud-paygo-vs-ptu-vs-self-hosted-k8s-tpm-tco-breakeven-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-cloud-paygo-vs-ptu-vs-self-hosted-k8s-tpm-tco-breakeven-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_cloud_paygo_vs_ptu_vs_self_hosted_k8s_tpm_tco_breakeven_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise Cloud PAYGO vs PTU vs Self-Hosted K8s GPU Full-TCO Break-Even & TPM/TPS Architecture Summary](../../assets/svg/enterprise-cloud-paygo-vs-ptu-vs-self-hosted-k8s-tpm-tco-breakeven-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | Option A: Pure Serverless PAYGO (`$2.0/1M in, $8.0/1M out` · 50% Prefix Cache Discount) | Option B: 100% Peak-Sized Cloud PTU (`180 PTUs` · Sized for Full `3.2×` Morning Spike) | Option C: Hybrid P60 Base PTU + PAYGO Spillover (`95 PTUs + AI Gateway Burst`) | Option D: Self-Hosted K8s/AKS + `vLLM/SGLang` (`16× Reserved H200` + Full 24×7 SRE Payroll) |
|---|---|---|---|---|
| **Target Workload Baseline** | `6.0B Tokens/month` (`70 QPS` daily avg · `224 QPS` morning peak · `PAR = 3.2×` · `4,000 in / 500 out`) | Same (`65%` shared system/RAG prefix hit rate · `P99 TTFT ≤ 300ms`) | Same (`95 PTUs` serve `84.6%` of total daily tokens; top `15.4%` burst spills over to PAYGO) | `15.0B–30.0B Tokens/month` (`175–350 QPS` sustained duty cycle or sovereign air-gap compliance) |
| **Peak Input / Output TPM & PTU Sizing** | `53.76M In TPM` + `6.72M Out TPM` (no capacity guarantee; vulnerable to `HTTP 429` throttling) | Accounting for `65%` prefix cache discount & `4×` output weight requires **`180 PTUs`** (**`68.8%` idle waste** off-peak) | Base commitment of only **`95 PTUs`** (**`88.2%` effective utilization**); peak bursts spill to PAYGO | `16× H200` (`4P:12D` disaggregated + `FP8`) delivers **`112M weighted TPM`** physical ceiling |
| **End-to-End SLA (`P99 TTFT` / `P99 ITL`)** | `920ms` / `28.5ms` (multi-tenant noisy-neighbor tail jitter) | **`245ms`** / **`11.2ms`** (dedicated cloud capacity reservation) | **`268ms`** / **`12.4ms`** (`84.6%` of traffic hits low-latency PTU lane; zero 429 drops) | **`135ms`** / **`6.8ms`** (dedicated `H200 NVLink` + `SGLang RadixCache`) |
| **3-Year 24×7 SRE Engineering Payroll** | **$0** (fully managed serverless) | **$0** (fully managed cloud SLA) | **$0** (automated gateway failover rule) | **`$1.44M / 3 yrs`** (`2.5 FTE` senior K8s/GPU/vLLM SREs on 24×7 rotation = `$480K/yr`) |
| **3-Year Total TCO at `6.0B Tokens/mo`** | **`$3.02M / 3 yrs`** (`$0.0140 / 1K` blended tokens) | **`$3.89M / 3 yrs`** (over-provisioned for `3.2×` morning peak; idle at night) | **`$1.98M / 3 yrs`** (**Mid-Scale Winner: `-49.0%` vs. 100% PTU, `-34.5%` vs. pure PAYGO**) | **`$2.70M / 3 yrs`** (`$1.26M` GPU reservation + `$1.44M` SRE payroll -> **Cost Inversion below `8.5B/mo`**) |
| **3-Year Total TCO at `15.0B Tokens/mo`** | **`$7.56M / 3 yrs`** (linear token bill explosion) | **`$8.64M / 3 yrs`** (`400 PTUs`) | **`$4.63M / 3 yrs`** (`220 PTUs` + PAYGO spillover) | **`$2.70M / 3 yrs` (High-Scale Winner: saves `$4.86M / -64.3%` vs. PAYGO, `-$1.93M` vs. Hybrid PTU)** |
| **Three Quantitative Break-Even Thresholds** | **Zone 1 (`< 1.2B Tokens/mo` or `< 14 QPS` avg)**: Use **Pure Serverless PAYGO + Prompt Caching** | **Never size PTUs for `100%` of peak traffic** when diurnal `PAR > 2.0×` | **Zone 2 (`1.2B – 8.5B Tokens/mo`)**: Use **P60 Base PTU + Serverless PAYGO Spillover** | **Zone 3 (`> 8.5B Tokens/mo` or Sovereign Air-Gap)**: Amortizes the `$1.44M` SRE floor — deploy **Self-Hosted K8s GPUs** |

---

## 2. Core Architectural Deep Dive: Exact QPS-to-TPM-to-PTU-to-GPU Formulas & The SRE Payroll Trap

### Q1: How do you convert business `QPS` and prompt/output lengths into exact `Input/Output TPM`, weighted `PTUs`, and self-hosted `GPU` counts?
1. **Step 1 — Converting Peak `QPS` ($Q_{\text{peak}} = \text{PAR} \cdot Q_{\text{avg}}$) to Raw `Input TPM` & `Output TPM`**:
   $$\text{TPM}_{\text{in, peak}} = 60 \times Q_{\text{peak}} \times L_{\text{in}}, \qquad \text{TPM}_{\text{out, peak}} = 60 \times Q_{\text{peak}} \times L_{\text{out}}$$
   For $Q_{\text{avg}} = 70\text{ QPS}$, $\text{PAR} = 3.2\times \implies Q_{\text{peak}} = 224\text{ QPS}$, $L_{\text{in}} = 4,000$, and $L_{\text{out}} = 500$:
   - $\text{TPM}_{\text{in, peak}} = 60 \times 224 \times 4,000 = \mathbf{53.76\text{M Input TPM}}$
   - $\text{TPM}_{\text{out, peak}} = 60 \times 224 \times 500 = \mathbf{6.72\text{M Output TPM}}$
2. **Step 2 — Weighted `PTU` Calculation with Prompt Caching ($h_{\text{cache}} = 65\%$) and Output Weight ($w_{\text{out}} = 4.0$)**:
   $$\text{TPM}_{\text{weighted, peak}} = \text{TPM}_{\text{in, peak}} \cdot (1 - d_{\text{cache}} \cdot h_{\text{cache}}) + w_{\text{out}} \cdot \text{TPM}_{\text{out, peak}} = 53.76\text{M} \times 0.675 + 4 \times 6.72\text{M} = \mathbf{63.17\text{M Weighted TPM}}$$
   At $\text{TPM}_{\text{per\_PTU}} = 350,000$ weighted TPM/PTU:
   - Sizing for `100%` of peak requires $\lceil 63.17\text{M} / 0.35\text{M} \rceil = \mathbf{180\text{ PTUs}}$ (`$3.89M` over 3 years), leaving `68.8%` of reserved capacity idle across the 24-hour cycle.
   - Sizing **Base PTUs at the `P60` diurnal percentile (`95 PTUs`)** captures **`84.6%` of total monthly tokens** inside the reserved lane at **`88.2%` utilization**, while the AI Gateway spills the remaining `15.4%` morning burst seamlessly to Serverless PAYGO — cutting 3-year TCO to **`$1.98M` (`-49.0%`)**.

### Q2: Why do internal TCO spreadsheets falsely claim self-hosted GPUs beat Cloud APIs at low traffic?
Because they omit **`$1.44M / 3 years` in 24×7 AI Infrastructure SRE engineering payroll** (`2.5 FTEs × $192K/yr` fully loaded to manage K8s upgrades, RoCE/NCCL debugging, Xid hardware replacement, and vLLM/SGLang releases). Below **`8.5B Tokens/month`**, this fixed `$1.44M` operational floor makes a `16× H200` self-hosted cluster (`$1.26M` hardware + `$1.44M` SRE = `$2.70M`) **more expensive** than **Hybrid P60 PTU + PAYGO (`$1.98M` at `6.0B/mo`)**. Above **`8.5B Tokens/month`** (`15B–30B Tokens/mo`), self-hosted K8s amortizes the SRE team and slashes 3-year TCO by **`-64.3%` to `-73.8%`** (`$2.70M` vs. `$7.56M` PAYGO at `15B/mo`).

---

## 3. Quantitative Decision Matrix Across Enterprise Traffic Tiers (3-Year Full TCO)

| Monthly Token Volume | Avg / Peak QPS (`PAR=3.2×`) | Option A: Pure PAYGO (3-Yr TCO) | Option B: 100% Peak PTU (3-Yr TCO) | Option C: Hybrid P60 PTU + PAYGO (3-Yr TCO) | Option D: Self-Hosted K8s GPU + SRE (3-Yr TCO) | Recommended Architecture (Winner) |
|---|---|---|---|---|---|---|
| **`0.5B Tokens/mo`** | `5.8` / `18.5 QPS` | **`$0.25M` ✅** | `$0.35M` (`16 PTUs`) | `$0.22M` | `$1.76M` (4 GPUs + `$1.44M` SRE ❌) | **Option A: Pure Serverless PAYGO + Prompt Cache** |
| **`2.5B Tokens/mo`** | `29` / `93 QPS` | `$1.26M` | `$1.62M` (`75 PTUs`) | **`$0.83M` ✅ (`40 PTUs`)** | `$2.07M` (8 GPUs + SRE ❌) | **Option C: Hybrid P60 PTU (`40 PTUs`) + PAYGO** |
| **`6.0B Tokens/mo`** | `70` / `224 QPS` | `$3.02M` | `$3.89M` (`180 PTUs`) | **`$1.98M` ✅ (`95 PTUs`)** | `$2.70M` (`16× H200` + SRE) | **Option C: Hybrid P60 PTU (`95 PTUs`) + PAYGO** |
| **`8.5B Tokens/mo` (Break-Even)** | `99` / `317 QPS` | `$4.28M` | `$5.51M` (`255 PTUs`) | **`$2.72M` ⚖️** | **`$2.70M` ⚖️ (Exact Crossover!)** | **8.5B Crossover: Transition from PTU to Self-Hosted K8s** |
| **`15.0B Tokens/mo`** | `175` / `560 QPS` | `$7.56M` ❌ | `$8.64M` (`400 PTUs`) ❌ | `$4.63M` (`220 PTUs`) | **`$2.70M` ✅ (`16× H200` Full Load)** | **Option D: Self-Hosted K8s `16× H200` + Cloud Burst** |
| **`30.0B Tokens/mo`** | `350` / `1,120 QPS` | `$15.12M` ❌ | `$17.28M` (`800 PTUs`) ❌ | `$9.18M` (`440 PTUs`) | **`$3.96M` ✅ (`32× H200` + SRE)** | **Option D: Self-Hosted K8s `32× H200` (`-73.8%` vs. PAYGO)** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Cap Base PTU Reservations at the `P55–P65` Diurnal Percentile**: Never buy PTUs for `100%` of your morning spike; configure your AI Gateway (`Azure APIM` / `Envoy AI Gateway`) to route base traffic to `P60` PTUs (`88%` utilization) and overflow `HTTP 429` or `>85%` token-bucket saturation seamlessly to Serverless PAYGO.
- [ ] **2. Enforce Prefix-Sticky Routing (`tenant_id + system_prompt_hash`)**: Maximize the `50%–75%` Prompt Caching discount on both Cloud PTU/PAYGO and self-hosted `SGLang/vLLM` pools.
- [ ] **3. Shift Non-Interactive Jobs to Cloud Batch API (`-50%`) or Nighttime K8s Kueue Tidal Preemption (`21:00–07:00`)**: Never run bulk document extraction or eval benchmarks on daytime interactive PTUs.
- [ ] **4. Enforce the `8.5B Tokens/Month` + `$1.44M` SRE Payroll Gate Before Buying GPUs**: Do not stand up self-hosted K8s GPU clusters for small workloads unless mandated by strict sovereign air-gap regulations.
