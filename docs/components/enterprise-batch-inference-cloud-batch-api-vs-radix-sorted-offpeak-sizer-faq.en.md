# Enterprise Batch Inference & Offline Data Pipeline Selection: Cloud Batch API (50% Off) vs. Radix-Sorted + Nighttime Tidal Batch Sizer

> **Target Audience**: **Cloud & AI Solution Architects** designing high-throughput offline LLM pipelines for CRM ticket classification, catalog translation, compliance auditing, and synthetic data generation. This guide compares **unsorted FIFO batch execution and managed cloud batch endpoints (`Azure OpenAI Global Batch`, `AWS Bedrock Batch Inference` at `50%` discount) vs. a self-hosted `Lexicographic Prefix-Sorted JSONL + SGLang RadixAttention (94.5% hit rate) + Nighttime Off-Peak Tidal Borrowing` architecture**, proving why running `15B` tokens/day in random arrival order yields `18.0%` prefix cache hits and burns `64× H200` GPUs (`$4.61M`), whereas **sorting batch inputs by `(System_Template_ID, Shared_Document_ID)` before submission + draining `75%` of daily volume overnight on borrowed daytime inference `H200` GPUs (`#859`)** shrinks the dedicated batch fleet to **`16× H200` (`$1.15M`, saving `$3.46M / -75.0%`)**.
> - **中文伴侣版本 (Chinese Companion)**: [企业级批量异步推理（Batch Inference）、海量数据清洗与离线合成数据管线选型指南](./enterprise-batch-inference-cloud-batch-api-vs-radix-sorted-offpeak-sizer-faq.md)
> - **Interactive H5 Learning Lab (`#483`)**: [batch-inference-cloud-batch-vs-radix-sorted-offpeak-lab.html](../h5/batch-inference-cloud-batch-vs-radix-sorted-offpeak-lab.html)
> - **Standalone HTML Sizer**: [enterprise-batch-inference-cloud-batch-api-vs-radix-sorted-offpeak-sizer.html](../reports/enterprise-batch-inference-cloud-batch-api-vs-radix-sorted-offpeak-sizer.html)
> - **7-Card 4:5 Visual Deck**: [enterprise-batch-inference-cloud-batch-api-vs-radix-sorted-offpeak-sizer-cards.html](../reports/enterprise-batch-inference-cloud-batch-api-vs-radix-sorted-offpeak-sizer-cards.html)

![Enterprise Batch Inference Architecture Summary](../../assets/svg/enterprise-batch-inference-cloud-batch-api-vs-radix-sorted-offpeak-sizer-faq-summary.svg)

---

## 1. Executive Summary (`15B` Offline Tokens/Day · `24-Hour` Completion SLA on `70B FP8`)

| Metric | ⛔ Anti-Pattern: Unsorted FIFO Dedicated Batch (or Online Co-Hosting) | ☁️ Option A: `Azure OpenAI Global Batch / AWS Bedrock Batch` (`50%` Discount) | ✅ Option B (Recommended ≥`5B` Tokens/Day): `Lexicographic Radix Sort + Nighttime Tidal Batch` | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Shared Prefix Cache Hit Rate** | `18.0%` (Random order evicts shared document KV) | Cloud-managed | **`94.5%` (DuckDB/Spark `ORDER BY (template_id, doc_id)` before dispatch)** | **`-93.3%` prefill FLOPs** |
| **Daytime Online SLA Interference** | ⛔ `4.8×` `P99 TTFT` spike if mixed with live API | `0.0%` (Separate quota pool) | **`0.0%` (`75%` volume runs `21:30–08:30` on borrowed idle `H200`s)** | **Zero daytime interference** |
| **Per-GPU Batch Throughput (`B=256+`)** | `~1,850 tok/s/GPU` | N/A | **`~7,400 tok/s/GPU` (Relaxed `80ms` TPOT + `94.5%` Radix hit)** | **`4.0×` higher output/GPU** |
| **Dedicated Batch Fleet & 3-Yr TCO** | `64× H200` (**`$4.61M`**) | `~$2.45M` (Best zero-ops `<2B` tokens/day) | **`16× H200` dedicated + `$0` night borrowed `48× H200` = `16× H200` (`$1.15M`)** | **Saves `$3.46M` (`-75.0%`)** |

---

## 2. Production Landing Checklist

- [ ] **Strict Real-Time vs. Batch Endpoint Separation**: Never send asynchronous ETL jobs (`SLA > 5 min`) to synchronous real-time endpoints; route cloud bursts to **`50%`-off Global Batch APIs**;
- [ ] **Pre-Dispatch Lexicographic Prefix Sorting**: Sort Parquet/JSONL inputs by `(system_prompt_id, shared_context_id)` in DuckDB/Spark prior to feeding `SGLang / vLLM`, locking prefix cache hit rates at **`>90%`**;
- [ ] **Nighttime Tidal Drain + High-Batch Tuning**: Drain `75%+` of daily batch queues overnight (`21:30–08:30`) on borrowed daytime inference GPUs (`#859`) with `--max-num-seqs 256+`.
