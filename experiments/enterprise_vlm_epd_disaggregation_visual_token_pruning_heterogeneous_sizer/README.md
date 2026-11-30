# Enterprise Multimodal VLM Three-Stage `E-P-D` (`Encoder – Prefill – Decode`) Heterogeneous Disaggregation, `4×` Visual Token Pruning & `SHA-256` Multi-Turn Visual KV Cache Sizer (`#686`)

Reproducible analytical model for **Deliverable `#686`**: sizing a **`150 QPS` peak (`96 QPS` average) Enterprise Multimodal Document-AI & Visual RAG Platform** (`Qwen2.5-VL-72B / InternVL-2.5-78B`, `6` high-resolution pages/frames per request) across:
- **Scheme A (`Monolithic Colocated VLM on 112× H200`)**: `ViT + Prefill + Decode` colocated on `H200 TP=4`, raw `12,800` visual tokens/req, stateless base64 re-upload (`P99 TTFT = 3,420 ms`, `P99 TPOT = 64.0 ms`, `54.2%` SLA Goodput, **`$2,425,600/yr`**).
- **Scheme B (`2-Stage PD Disaggregated on 64× H200`)**: `ViT` colocated on Prefill `H200`, `4×` visual token merge (`3,200` tok/req), no cross-turn image cache (`P99 TTFT = 840 ms`, `P99 TPOT = 16.4 ms`, `83.5%` SLA Goodput, **`$1,417,984/yr`**).
- **Scheme C (`#686 Recommended 3-Stage Heterogeneous E-P-D: 16× L40S Stage-E + 12× H200 Stage-P + 20× H200 Stage-D`)**: Dedicated `L40S` Vision Encoder pool + `2×2 PixelUnshuffle + High-Freq OCR Tile Retention` (`12,800 → 3,200` visual tokens/req, `94.3%` vs. `94.8%` DocVQA) + Content-Addressed `SHA-256(image_bytes + tile_spec)` L2 RDMA Visual Embedding & KV Cache (`82.5%` multi-turn/shared-doc hit rate, `50.0 MiB` RDMA transfer in `1.25 ms`) — achieving **`P99 TTFT = 295 ms` (`11.59×` faster)**, **`P99 TPOT = 12.8 ms` (`5.00×` faster)**, **`99.6%` SLA Goodput**, and **`$848,320/yr` TCO** (saving **`$1,577,280/yr` / `$4,731,840` over 3 years / `-65.0%`** vs. Scheme A and cutting `H200` count by **`-71.4%` (`112 → 32× H200`)**).

## Run

```bash
python experiments/enterprise_vlm_epd_disaggregation_visual_token_pruning_heterogeneous_sizer/run.py
pytest tests/test_enterprise_vlm_epd_disaggregation_visual_token_pruning_heterogeneous_sizer.py
```
