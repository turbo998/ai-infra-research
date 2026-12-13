# 🏆 `540th` Interactive H5 Lab Milestone: Enterprise Multimodal VLM (`Qwen2.5-VL / InternVL`) `AnyRes / NaViT` Visual Token Sizer & `EPD` (`Encoder-Prefill-Decode`) 3-Way Disaggregation Guide (`#925`)

> 🌐 **Language**: **[简体中文 (`enterprise-multimodal-vlm-anyres-visual-token-epd-disaggregation-925-faq.md`)](enterprise-multimodal-vlm-anyres-visual-token-epd-disaggregation-925-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`🏆 #540 Milestone`)**: **[Open Multimodal VLM Visual Token Calculator & EPD 3-Way Disaggregation H5 Lab](../h5/multimodal-vlm-anyres-epd-disaggregation-925-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-multimodal-vlm-anyres-visual-token-epd-disaggregation-925-sizer.html](../reports/enterprise-multimodal-vlm-anyres-visual-token-epd-disaggregation-925-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-multimodal-vlm-anyres-visual-token-epd-disaggregation-925-cards.html](../reports/enterprise-multimodal-vlm-anyres-visual-token-epd-disaggregation-925-cards.html)**
> 🔗 **Related Deep Dives**: [PD Disaggregation & KV RDMA Sizer (`#911`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-faq.en.md) · [Heterogeneous GPU Fleet (`#921`)](enterprise-heterogeneous-gpu-pd-h100-b200-h200-mi325x-nixl-921-faq.en.md)

![Enterprise Multimodal VLM Visual Token Sizer & EPD Disaggregation Summary](../../assets/svg/enterprise-multimodal-vlm-anyres-visual-token-epd-disaggregation-925-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **The Exact Visual Token Hand-Calculation Formula (`1 Visual Token = 28 × 28 = 784 Pixels`)**:
   - With a `14 × 14` ViT patch and `2 × 2` spatial merger (`Qwen2.5-VL` / `InternVL`), every `28 × 28` pixel block becomes `1` LLM token:
     $$\boxed{N_{\text{vis\_image}} = \left\lceil \frac{W}{28} \right\rceil \times \left\lceil \frac{H}{28} \right\rceil, \quad N_{\text{vis\_video}} = \left\lceil \frac{T_{\text{sec}} \times \text{FPS}}{2} \right\rceil \times N_{\text{vis\_frame}}}$$
   - An uncapped `4K (3840 × 2160)` image generates **`10,584` visual tokens**; capping `max_pixels` with adaptive ROI tiling trims it to **`2,560` tokens (`-75.8%`)**.
2. **Why Multimodal Serving Requires 3-Way `EPD` (`Encoder-Prefill-Decode`) Disaggregation (`-$2.99M / -64.9%`)**:
   - Running a tiny `0.6B ViT` vision encoder inside a `TP=8` `72B LLM` group on `H200` creates a **`38.4%` synchronization bubble**.
   - Splitting into **Pool E (`8× L40S`, `TP=1` ViT + `SHA-256` Vision Embedding Cache) → Pool P (`8× H100`, `TP=4` Prefill) → Pool D (`12× H200`, `TP=4` Decode)** cuts `P99 TTFT` **`4.84×` (`1,840 → 380 ms`)**, `P99 ITL` to **`11.6 ms`**, and 3-year TCO from `$4.61M` (`64× H200`) to **`$1.62M` (`28` GPUs, saving `$2.99M / -64.9%`)**.

| Metric (Enterprise 72B VLM Service) | ⛔ Monolithic Colocated `TP=8` (`64× H200`) | ⚠️ 2-Way PD (ViT Coupled with Prefill) | ✅ **3-Way `EPD` (`8×L40S ViT + 8×H100 P + 12×H200 D`)** | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **ViT TP-Barrier Idle Bubble** | `38.4%` | `26.5%` | **`0.0%` (`TP=1` ViT on dedicated `L40S`)** | **Zero H100/H200 stall** |
| **Multi-Turn Image Re-Encoding Rate** | `100%` | `100%` | **`0.0%` (`SHA-256` Vision Embedding Cache)** | **Instant follow-up turns** |
| **`P99 TTFT` & `P99 ITL`** | `1,840 ms` / `48.0 ms` | `790 ms` / `11.8 ms` | **`380 ms` (`4.84×`) / `11.6 ms` (`4.14×`)** | **Smooth multimodal UX** |
| **Required Fleet & 3-Year TCO** | `64× H200` (`$4.61M`) | `40× H200` (`$2.88M`) | **`28 GPUs` (`$1.62M` Total 3-Yr TCO)** | **Saves `$2.99M (-64.9%)`** |

---

## ✅ 2. Pre-Production Checklist

- [ ] **Enforce gateway `max_pixels` (`<= 2,560` visual tokens/image)** and cache projected FP8 vision embeddings by `SHA-256` hash;
- [ ] **Decouple the `0.4B–0.6B ViT` encoder onto a `TP=1 L40S` pool (`EPD` architecture)**.
