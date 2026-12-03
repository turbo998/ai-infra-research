# Enterprise AI Platform End-to-End Selection Guide: `Serverless PAYGO` vs. `Reserved PTU` vs. `Self-Hosted K8s/AKS + vLLM V1/SGLang` All-In TCO Crossover (Including SRE FTEs), 5-Way `AI Gateway` Matrix (`Azure APIM / Envoy GIE / LiteLLM / Kong / Higress`) & `2026` 7-Breakthrough Radar (`#744`)

> **Language / 语言**: [简体中文](./enterprise-cloud-paygo-ptu-aks-tco-gateway-2026-breakthrough-radar-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/cloud-paygo-ptu-aks-tco-gateway-2026-breakthrough-radar-lab.html) · [🧮 Interactive HTML Sizer](../reports/enterprise-cloud-paygo-ptu-aks-tco-gateway-2026-breakthrough-radar-sizer.html) · [🃏 7-Card 4:5 Visual Deck](../reports/enterprise-cloud-paygo-ptu-aks-tco-gateway-2026-breakthrough-radar-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_cloud_paygo_ptu_aks_tco_gateway_2026_breakthrough_radar_sizer/run.py)

![Enterprise Cloud PAYGO vs PTU vs Self-Hosted AKS TCO, AI Gateway & 2026 Breakthrough Radar Summary](../../assets/svg/enterprise-cloud-paygo-ptu-aks-tco-gateway-2026-breakthrough-radar-sizer-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Two Real-World TCO Crossovers Once You Include GPU SRE Engineering Headcount (`2 FTEs × $180K/yr = $30,000/mo`)**:
   - **Crossover #1 (`< 12B Tokens/mo` or Duty Cycle `< 24%`)**: Use **`Serverless PAYGO + 75% Prompt Caching + Async Batch API`**. Self-hosting early wastes `$30K/mo` in SRE payroll plus idle GPUs (`2.35×` cost inversion).
   - **Crossover #2 (`12B – 55B Tokens/mo` vs. `> 55B Tokens/mo`)**: Between `12B` and `55B Tokens/mo`, **`P65 Reserved PTU + 35% Peak Cached PAYGO Spillover`** wins (`0` SRE headcount). Above **`55B Tokens/mo` (e.g., `90B Tokens/mo` across `42` enterprise apps)**, **`Self-Hosted AKS/K8s (16× H200 SGLang/vLLM V1 Base) + Cloud Spillover`** costs **`$64,960/mo` (`$2,338,560` over 3 years including `$1.08M` for 2 SRE FTEs)**, saving **`$7,295,040 / -75.7%`** vs. 100%-Peak Cloud PTU (`$9.63M`) and **`$6,085,440 / -72.2%`** vs. Uncached PAYGO (`$8.42M`) at **`$0.72 / 1M` all-in (`$0.39 / 1M` compute-only)**!
2. **Two-Tier AI Gateway Architecture (`Northbound Azure APIM / Kong / Higress` + `Southbound Envoy AI Gateway K8s GIE EPP`)**:
   - Northbound enforces `Entra ID OBO` auth, department chargeback, PII guardrails, and `<2 ms` `PTU → PAYGO` spillover; Southbound `Envoy GIE Endpoint Picker` routes requests by live GPU `Prefix-Tree KV` residency and queue depth, lifting cluster prefix cache hit rate from `24.5%` (round-robin) to **`91.8%`** (`4.12×` faster `P99 TTFT = 286 ms` at `1.35 ms` proxy latency).

---

## 🚀 2. Mandatory Pillar: `2026` Top 7 AI Infra Capability Breakthrough Radar

| # | 2026 Breakthrough Domain | Reference Stack / Silicon | Verified Architectural Gain | SA Action Item |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Elastic PD & `1.8s` Sub-Second Role Flipping** | `NVIDIA Dynamo + NIXL + Mooncake` | `88%` layer-wise KV overlap; `1.8s` Pinned-DRAM warm P↔D role switch | Reserve `12.5%–20% Flex` GPUs in every PD cluster |
| **2** | **Zero-Overhead Scheduler & Piecewise Graphs** | `vLLM V1` & `SGLang RadixAttention` | `+54% to +110%` throughput under mixed chunked prefill | Upgrade legacy `vLLM v0.x` fleets to `vLLM V1` / `SGLang` |
| **3** | **Latent & Hybrid Linear Attention KV Compression** | `DeepSeek MLA` & `3:1 Hybrid Mamba-2` | `-78.5%` KV HBM footprint and cross-node PD RDMA bandwidth | Standardize on `MLA` or `3:1 Hybrid` for `>=32K` context |
| **4** | **Hardware `NVFP4` & 72-GPU Copper Supernodes** | `Blackwell B200/B300 (288GB)` & `GB200 NVL72` | `2×–3×` lower `$/1M` Decode cost (`$0.014–$0.042/1M`) | Mandate cold-plate `DLC` for racks `>45 kW` |
| **5** | **Native Multi-Token Prediction (`MTP / EAGLE-3`)** | `DeepSeek MTP` & `EAGLE-3` | `1.82×–2.45×` lossless single-stream Decode speedup | Enable `MTP/EAGLE-3` with batch cutoff `B_local <= 48` |
| **6** | **KV-Aware Kubernetes Inference Gateway (`GIE`)** | `Envoy AI Gateway + K8s GIE EPP` | Lifts multi-replica prefix cache hit rate from `24.5%` to `91.8%` | Replace round-robin Ingress with `K8s GIE EPP` |
| **7** | **Lossless Packet Spraying & GPU-Direct `IBGDA`** | `UEC 1.0 / Spectrum-X` + `DeepEP` | `95.2%` per-port `busbw` (`47.6 GB/s`) at `-44.2%` switch CapEx | Deploy `1:1 Rail` AI Ethernet with `ECN << PFC` |

---

## 📊 3. Quantitative `90B Tokens/Month` Platform & Gateway Evaluation Matrix

| Metric | 1. Uncached `PAYGO`<br>+ Round-Robin Proxy | 2. 100%-Peak Cloud `PTU`<br>(`1,030 PTUs` · Idle Nights) | 3. Cloud `P65 PTU`<br>+ `APIM` Cached PAYGO Burst | 4. Hybrid `AKS 16×H200` + `APIM×Envoy GIE`<br>**(Includes `$30K/mo` `2 SRE FTEs`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Cluster / Quota & Staffing** | `0 PTU` (`0 SRE`) | `1,030 PTUs` (`0 SRE`) | `360 PTUs + Burst` (`0 SRE`) | **`16× H200` + `2 SRE FTEs` + Burst** |
| **Global Prefix Cache Hit Rate** | `0.0%` | `24.5%` | `75.0%` | **`91.8%` (`Envoy GIE EPP` KV-Aware)** |
| **`P99 TTFT` Latency** | `1,420.0 ms` ❌ | `680.0 ms` ⚠️ | `390.0 ms` ✅ | **`286.0 ms` ✅ (`4.97×` faster)** |
| **All-In Monthly Spend** | `$234,000 / mo` | `$267,600 / mo` ❌ | `$94,200 / mo` | **`$64,960 / mo` (incl. `$30K` SREs)** |
| **3-Year All-In TCO** | `$8,424,000` | `$9,633,600` | `$3,391,200` | **`$2,338,560` (`-75.7%` / Saves `$7.30M`)** |
| **All-In `$/1M Tokens`** | `$2.60 / 1M` | `$2.97 / 1M` | `$1.05 / 1M` | **`$0.72 / 1M` (`$0.39/1M` compute-only)** |

---

## ✅ 4. Pre-Production Architect Checklist

- [ ] **Include `$30,000/mo` (`2 FTE`) GPU SRE engineering cost in every self-hosted K8s TCO model**; stay on `Cached PAYGO` or `P65 PTU + Burst` below `55B Tokens/mo` unless data sovereignty mandates on-prem deployment.
- [ ] **Pair Northbound `Azure APIM / Kong / Higress` with Southbound `Envoy AI Gateway (K8s GIE EPP)`** to sustain `>90%` prefix cache hit rates across multi-replica GPU pools.
