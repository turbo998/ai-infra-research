# Enterprise End-to-End RAG Latency Budget (`<450ms TTFT` 6-Stage Waterfall) & `1:2:5` Heterogeneous Fleet Ratio (`CPU DiskANN/BM25` + `L40S FP8 Embedding/Reranker` + `H200 70B PD`) Capacity Sizer (`#697`)

> **Language / 语言**: [简体中文](./enterprise-e2e-rag-latency-budget-heterogeneous-cpu-l40s-h200-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/e2e-rag-latency-budget-heterogeneous-cpu-l40s-h200-sizer-lab.html) · [🧮 Interactive Capacity Sizer](../reports/enterprise-e2e-rag-latency-budget-heterogeneous-cpu-l40s-h200-sizer.html) · [🃏 7-Card 4:5 Visual Report](../reports/enterprise-e2e-rag-latency-budget-heterogeneous-cpu-l40s-h200-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_e2e_rag_latency_budget_heterogeneous_cpu_l40s_h200_sizer/run.py)

---

## 📌 3-Minute Executive Summary for Cloud & AI Solution Architects

When an enterprise RAG platform breaches its `<450 ms P99 TTFT` SLA (`P99 TTFT = 2,680 ms`), buying more `H200` GPUs for the `70B` LLM attacks the wrong bottleneck: **in an unoptimized RAG pipeline, `46.4%` (`1,235 ms`) of the delay occurs before the first token reaches the `70B` LLM, and the remaining `1,432 ms` LLM prefill stall is caused by feeding `Top-25` unpruned chunks (`16,384 tokens`) into the generator without high-precision reranking!**

For a **`300 QPS` peak (`200M` vector chunks, SLA: $\text{E2E P99 TTFT} \le 450\text{ ms}$ and $\text{P99 TPOT} \le 18\text{ ms}$)** enterprise knowledge platform, this playbook establishes the 6-stage latency waterfall and the **`1 : 2 : 5` Heterogeneous GPU Sizing Law**:

1. **6-Stage `<450ms P99 TTFT` Waterfall (`2,680.0 ms → 375.0 ms`, `7.15×` Faster)**:
   - **Stage 1 (Query Expansion & Dense Embedding `BGE-M3`)**: `425.0 ms → 9.5 ms` (`44.74×` faster via `4× L40S` TensorRT FP8 dynamic batching).
   - **Stage 2 (`200M`-Chunk Hybrid Retrieval)**: `190.0 ms → 18.5 ms` (`10.27×` faster via Pre-Filter `RoaringBitmap` ACL + parallel `DiskANN PQ64 + BM25 Top-60`).
   - **Stage 3 (Two-Stage Funnel Reranking `BGE-Reranker-v2-m3`)**: `620.0 ms → 16.0 ms` (`38.75×` faster via `RRF Top-60 → Late-Interaction Top-20 → 8× L40S TRT FP8 unpadded Top-5`).
   - **Stage 4 (Context Pruning `Top-25 16,384 tok → Top-5 3,072 tok`)**: `3.0 ms` (**cuts `70B` LLM prefill tokens by `-81.25%` while lifting `NDCG@5` from `76.4%` to `94.2%`**).
   - **Stage 5 + 6 (`70B-FP8` PD-Disaggregated Prefill + First Token)**: `1,445.0 ms → 328.0 ms` (`315ms + 13ms`) → **Total `E2E P99 TTFT = 375.0 ms`**.
2. **The `1 : 2 : 5` Golden Heterogeneous Fleet Ratio (`4× L40S Embed : 8× L40S Rerank : 20× H200 70B PD`)**:
   - Every `$0.82/h` `L40S` GPU dedicated to FP8 reranking saves `5–8` `$2.48/h` `H200` GPUs downstream, slashing `H200` count by **`-77.3%` (`88 → 20`)** and saving **`$4,177,920` over 3 years**.

![Enterprise End-to-End RAG Latency Budget & 1:2:5 Heterogeneous Sizer Summary](../../assets/svg/enterprise-e2e-rag-latency-budget-heterogeneous-cpu-l40s-h200-sizer-faq-summary.svg)

---

## 📊 Three-Scheme Hardware Ratio, `E2E P99 TTFT`, `NDCG@5` & 3-Year TCO Matrix (`300 QPS`)

| Dimension | Scheme A: Homogeneous `H200` + `Top-25 (16K)` Unpruned<br>(`88× H200`) | Scheme B: Homogeneous `H200` + `Top-5 (3K)` Rerank<br>(`36× H200`) | Scheme C (`#697` Recommended): `1:2:5` Heterogeneous Ratio<br>(`4 L40S Embed + 8 L40S Rerank + 20 H200 PD`) |
| :--- | :---: | :---: | :---: |
| **Fleet Composition (`L40S + H200`)** | `0× L40S` + `88× H200` | `0× L40S` + `36× H200` | **`12× L40S` + `20× H200` (`-77.3%` `H200`s)** |
| **End-to-End `P99 TTFT` (`≤450ms`)** | `2,680.0 ms` ❌ | `440.0 ms` ✅ | **`375.0 ms` ✅ (`7.15×` faster)** |
| **Decode `P99 TPOT` (`≤18ms`)** | `48.6 ms` ❌ | `15.2 ms` ✅ | **`13.4 ms` ✅** |
| **Answer Quality (`NDCG@5`)** | `76.4%` | `94.2%` ✅ | **`94.2%` ✅ (`+17.8 pts`)** |
| **Joint `SLA Goodput`** | `38.4%` ❌ | `96.8%` | **`99.6%` (`+61.2 pts`)** |
| **3-Year Total TCO** | `$5,741,472` | `$2,348,784` | **`$1,563,552` (Saves `$4,177,920` over 3 years)** |
