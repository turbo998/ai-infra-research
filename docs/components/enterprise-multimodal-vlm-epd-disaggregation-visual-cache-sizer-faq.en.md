# Enterprise Multimodal `VLM / Video-RAG` Three-Stage `E-P-D` Heterogeneous Disaggregation Guide: `Cloud Vision API` vs. `Colocated VLM` vs. `8×L40S ViT Encode + SHA-256 Visual Cache + 24×H200 PD` Sizer (`#753`)

> **Language / 语言**: [简体中文](./enterprise-multimodal-vlm-epd-disaggregation-visual-cache-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/multimodal-vlm-epd-disaggregation-visual-cache-lab.html) · [🧮 Interactive HTML Sizer](../reports/enterprise-multimodal-vlm-epd-disaggregation-visual-cache-sizer.html) · [🃏 7-Card 4:5 Visual Report](../reports/enterprise-multimodal-vlm-epd-disaggregation-visual-cache-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_multimodal_vlm_epd_disaggregation_visual_cache_sizer/run.py)

![Enterprise Multimodal VLM 3-Stage E-P-D Disaggregation & Visual Cache Sizer Summary](../../assets/svg/enterprise-multimodal-vlm-epd-disaggregation-visual-cache-sizer-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Colocating `0.6B ViT` Vision Encoding with `72B` LLM Decode on `H200` Spikes `P99 ITL` to `78.5 ms` and Wastes `72.7%` of `H200` Fleet**:
   - Vision Transformer (`ViT`) encoding is stateless and compute-bound with tiny weights (`~1.5 GB`), whereas `72B` LLM Decode is HBM-bandwidth-bound. Running both inside a colocated `H200 TP=4` worker stalls active Decode streams for `145 ms` whenever a 4-image request arrives (`88× H200`, `$5.74M` 3-year TCO).
2. **Three-Stage `E-P-D` (`Encode-Prefill-Decode`) Heterogeneous Disaggregation + `2×2` Visual Token Merger + `Image SHA-256` Cache (`82%` Multi-Turn Hit)**:
   - Offloads `nvJPEG + ViT + 2×2 Merger` (`10,240 → 2,560` visual tokens) onto **`8× NVIDIA L40S` (`TP=1`)**, caches visual embeddings & `Stage-P` KV by **`Image SHA-256`** (`82%` hit across multi-turn document/product follow-ups $\implies 461$ effective visual tokens/req), and runs LLM `PD` on **`24× H200` (`10P + 14D`)**.
   - Shrinks `H200` count by **`-72.7%` (`88 → 24× H200`)**, speeds `P99 TTFT` by **`5.40×` (`1,890 → 350 ms`)** and `P99 ITL` by **`5.81×` (`78.5 → 13.5 ms`)**, and cuts 3-year TCO by **`-69.7%` (`$5.74M → $1.74M`, saving `$4.00M` vs. colocated and `$5.10M` vs. Cloud Vision APIs)**.

---

## 📊 2. 4-Way Multimodal VLM Architecture Comparison Matrix (`180 QPS` · `4` High-Res Images/Req)

| Metric | 1. Cloud Vision API<br>(`GPT-4o / Gemini Vision`) | 2. Colocated VLM on `H200`<br>(`88× H200` · Unpooled) | 3. 2-Stage `PD` on `H200`<br>(`52× H200` · ViT in P-Pool) | 4. `#753` 3-Stage `E-P-D` +<br>**`8×L40S + 24×H200` + `SHA-256` Cache** |
| :--- | :---: | :---: | :---: | :---: |
| **Hardware Fleet** | Cloud PAYGO | `88× H200` | `52× H200` (`24P+28D`) | **`8× L40S (E) + 10× H200 (P) + 14× H200 (D)`** |
| **Effective Visual Tokens Computed/Req** | `5,120 Tok` | `10,240 Tok` ❌ | `2,560 Tok` | **`461 Tok` (`2×2` Pool + `82%` SHA-256 Hit)** |
| **`P99 TTFT` (`SLO ≤ 450ms`)** | `720.0 ms` ❌ | `1,890.0 ms` ❌ | `510.0 ms` ⚠️ | **`350.0 ms` ✅ (`5.40×` faster)** |
| **`P99 ITL` (`SLO ≤ 18ms`)** | `24.0 ms` | **`78.5 ms` ❌** | `15.2 ms` ✅ | **`13.5 ms` ✅ (`5.81×` faster)** |
| **`DocVQA` Chart/Table Accuracy** | `95.2%` | `94.8%` | `94.6%` | **`94.7%` (Lossless)** |
| **Dual-SLO `Goodput %`** | `68.0%` | `42.6%` ❌ | `91.5%` | **`99.5%` ✅** |
| **3-Year All-In TCO (`USD`)** | `$6,840,000` | `$5,741,472` | `$3,392,688` | **`$1,738,272` (Saves `$4.00M–$5.10M`)** |

---

## ✅ 3. Pre-Production Architect Checklist

- [ ] **Decouple `Stage-E` (`L40S TP=1` Vision Encoder) from `Stage-P/D` (`H200` LLM Pools)** and cache visual embeddings by `Image SHA-256`.
