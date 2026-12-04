# Enterprise AI-Native Search, `48ms` Single-Forward Generative Ranking & `FLUX-FP8` Multimodal Creative Factory Sizing Guide: `Cloud Image APIs ($21.6M) + Autoregressive Rerank` vs. `4×L40S + 8×H200 Single-Forward Scorer + 8×H200 FLUX-FP8 ($0.0012/img)`

> **Language / 语言**: [简体中文](./enterprise-ai-search-generative-rec-multimodal-ecommerce-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/ai-search-generative-rec-multimodal-ecommerce-lab.html) · [🧮 HTML Interactive Sizer](../reports/enterprise-ai-search-generative-rec-multimodal-ecommerce-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-ai-search-generative-rec-multimodal-ecommerce-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_ai_search_generative_rec_multimodal_ecommerce_sizer/README.md)

![Enterprise AI Search, Generative Ranking & Multimodal Factory Summary](../../assets/svg/enterprise-ai-search-generative-rec-multimodal-ecommerce-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Read)

| Dimension | Option A: Commercial Image Generation API (`$0.04/img`) + Cloud Rerank API | Option B: Online Autoregressive LLM Reranking + 28-Step `FLUX-BF16` (`120× H200`) | Option C (Recommended): **`4×L40S` Intent/ANN + `8×H200` Single-Forward Logit Scorer (`48ms P99`) + `8×H200` `FLUX.1-FP8 + 8-Step LoRA + TeaCache` Visual Factory** |
| :--- | :--- | :--- | :--- |
| **Target Scenario** | `<2,000` images/day marketing prototypes | Naive generative recommendation setups running multi-token decoding in the hot path | **E-commerce, retail, and digital media platforms (`2,500 QPS` real-time search/ranking @ `P99 ≤ 85ms` + `500,000` personalized `1024×1024` product images/day = `15M` images/mo)** |
| **Search Ranking `P99` Latency & `CVR` Lift** | `220 ms` (too slow for core search SLA) | **`420 ms` (violates `85ms` search budget due to 100-token autoregressive decoding)** | **`48 ms` (`8.75×` faster! Zero decode steps via prefill-only `Logit("Yes")` scoring over cached SKU KV blocks; lifts `CVR` by `+11.8%`)** |
| **Unit `1024×1024` Image Latency & Cost** | `3.5s` · **`$0.040 / image` (`$600K/mo` = `$21.60M` over 3 years!)** | `1.52s / image` (28-step BF16 DiT requires `24× H200`) | **`0.42s / image` (`3.62×` faster! Unit cost drops to `$0.0012 / image` — `-97.0%` vs. Cloud API)** |
| **Total GPU Fleet & 3-Year TCO** | `0` self-hosted GPUs · **`$25.20M` 3-Yr API Bill** | **`120× H200`** (`96×` Rec + `24×` Image) · **`$9.45M` 3-Yr TCO** | **`4× L40S + 16× H200` (`8×H200` Search/Rec + `8×H200` Visual Factory, `-86.7%` H200s) · `$1.33M` 3-Yr TCO (`$23.87M / -94.7%` saved)** |

> **Architect's Takeaway**: Running autoregressive text decoding inside a `2,500 QPS` search ranking loop takes `420ms` and burns **`96× H200`**, while generating `500,000` personalized product images/day (`15M/month`) on `$0.04/image` cloud APIs costs **`$21.60M` over 3 years**. By combining **(1) Single-Forward Prefill-Only Logit Scoring (`max_tokens=1`) on `8× H200`** (scoring Top-50 candidate SKUs via $\sigma(\text{Logit}(\text{"Yes"}) - \text{Logit}(\text{"No"}))$ in **`48ms P99`** with zero autoregressive decode steps, lifting conversion by **`+11.8%`**) and **(2) an `8× H200` Multimodal Visual Factory running `FLUX.1-dev-FP8` + `8-Step Distillation LoRA` + `TeaCache`** (`0.42s` per `1024×1024` image = `19.0 images/s` peak at **`$0.0012/image`**), enterprises cut `H200` GPUs by **`-86.7%` (`120 → 16× H200`)** and save **`$23.87M (-94.7%)` over 3 years**.

---

## 2. Quantitative Sizing Math & Pre-Production Checklist

1. **Online `2,500 QPS` Single-Forward Generative Reranker (`4× L40S + 8× H200`)**:
   - `4× L40S` handle query intent expansion and ANN vector retrieval (`14ms`).
   - `8× H200` score 50 candidate SKUs/query using pre-cached SKU KV blocks and a single prefill forward pass (`390 QPS/H200` at `34ms`, total `P99 = 48ms`).
2. **Daily `500,000`-Image `FLUX.1-FP8` Factory (`8× H200`)**:
   - At `0.42s` per `1024×1024` image (`2.38 images/s/H200`), `8× H200` deliver **`19.0 images/s` (`1.64M` images/day capacity)**, easily absorbing the `15.0 images/s` daytime marketing peak.
- **Pre-Production Checklist**:
  - [ ] Enforce `max_tokens=1` and `logprobs=2` on all synchronous search/recommendation LLM ranking calls.
  - [ ] Lock foreground product pixels via alpha-mask inpainting so brand logos and packaging text suffer `0.0%` hallucination.
