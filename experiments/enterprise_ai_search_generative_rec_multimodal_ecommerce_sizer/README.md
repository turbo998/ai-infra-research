# Experiment `#779`: Enterprise AI Search, `48ms` Single-Forward Generative Ranking & `FLUX-FP8` Visual Factory Sizer

Reproducible capacity & 3-year TCO model across `2,500 QPS` real-time search/ranking + `500,000` personalized `1024×1024` product images/day (`15M/month`) comparing **Cloud Image + Rerank APIs (`$25.20M`)**, **Autoregressive LLM Reranking + 28-Step BF16 DiT (`120× H200`, `$9.45M`)**, and **`4× L40S` + `8× H200` Single-Forward Prefill-Only Logit Scorer (`48ms P99`, `+11.8% CVR`) + `8× H200` `FLUX.1-FP8 + 8-Step LoRA + TeaCache` Visual Factory (`0.42s/image`, `$0.0012/image`, `$1.326M` 3-yr TCO)**.

## Run

```bash
python experiments/enterprise_ai_search_generative_rec_multimodal_ecommerce_sizer/run.py
```
