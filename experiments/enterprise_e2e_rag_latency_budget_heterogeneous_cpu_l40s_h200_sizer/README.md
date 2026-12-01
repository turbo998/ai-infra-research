# Experiment `#697`: Enterprise End-to-End RAG Latency Budget (`<450ms TTFT` 6-Stage Waterfall) & `1:2:5` Heterogeneous Fleet (`CPU DiskANN` + `12× L40S FP8 Embed/Rerank` + `20× H200 70B PD`) Capacity Sizer

Reproducible analytical model decomposing end-to-end RAG latency across all 6 stages at `300 QPS` over `200M` vector chunks, proving why `68%` of naive RAG `TTFT` occurs before the `70B` LLM and how `Top-5` reranking + heterogeneous `L40S / H200` sizing slashes `H200` count by `77.3%`.

## Run & Verify

```bash
python experiments/enterprise_e2e_rag_latency_budget_heterogeneous_cpu_l40s_h200_sizer/run.py
python -m unittest tests/test_enterprise_e2e_rag_latency_budget_heterogeneous_cpu_l40s_h200_sizer.py
```

## Key Quantitative Outputs (`results.json`)

- **6-Stage `<450ms` Waterfall (`2,680 ms → 375 ms`, `7.15×` Faster)**: Stage-1 Embed `9.5 ms` + Stage-2 Pre-Filter Hybrid DiskANN/BM25 `18.5 ms` + Stage-3 Two-Stage Funnel FP8 Rerank `16.0 ms` (`38.75×` faster than `620 ms` BF16 Top-100) + Stage-4 Top-5 Pruning `3.0 ms` (`16,384 → 3,072 tok`, `-81.25%` LLM input) + Stage-5 `70B` Prefill `315.0 ms` + Stage-6 First Token `13.0 ms` = **`375.0 ms`**.
- **`1:2:5` Golden Heterogeneous Fleet Ratio (`4× L40S Embed : 8× L40S Rerank : 20× H200 70B PD`)**: Cuts `H200` count from `88` to **`20` (`-77.3%`)**, lifts `NDCG@5` from `76.4%` to **`94.2%`**, and saves **`$4,177,920` over 3 years**.
