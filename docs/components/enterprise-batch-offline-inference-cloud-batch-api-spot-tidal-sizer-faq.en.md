# Enterprise Batch & Offline High-Throughput Inference Architecture & Sizing Guide: `Cloud 50%-Off Batch APIs (Azure / OpenAI / Bedrock)` vs. `Online-Mode Serving` vs. `Template-Sorted RadixCache (94.2% Hit) + B=384 Throughput Mode + Nighttime Tidal Borrow`

> **Language / 语言**: [简体中文](./enterprise-batch-offline-inference-cloud-batch-api-spot-tidal-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/batch-offline-inference-cloud-batch-api-spot-tidal-lab.html) · [🧮 HTML Interactive Sizer](../reports/enterprise-batch-offline-inference-cloud-batch-api-spot-tidal-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-batch-offline-inference-cloud-batch-api-spot-tidal-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_batch_offline_inference_cloud_batch_api_spot_tidal_sizer/README.md)

![Enterprise Batch & Offline High-Throughput Inference Summary](../../assets/svg/enterprise-batch-offline-inference-cloud-batch-api-spot-tidal-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Read)

| Dimension | Option A: Cloud `50%-Off Batch API` (`Azure OpenAI Global Batch / AWS Bedrock Batch`) | Option B: Running Offline Batch on Online Real-Time Cluster (`B=36` Capped for `ITL ≤ 15ms` + Unsorted FIFO) | Option C (Recommended): **`SGLang / vLLM` Throughput-Max Engine (Template-Sorted `94.2%` Prefix Hit + `B=384` Uncapped ITL + `16×H200` Base + `32×H200` Nighttime Tidal Borrow)** |
| :--- | :--- | :--- | :--- |
| **Target Scenario** | Ad-hoc one-off jobs (`<50B` tokens/mo) without self-hosted GPU clusters | Unisolated architectures sending nightly cron jobs directly to real-time chat endpoints | **E-commerce catalog enrichment, call-center QA, compliance risk tagging (`120M` jobs/day · `180B` tokens/day · `5.4T` tokens/mo · `≤12h` SLA)** |
| **Effective Throughput / H200 (`Tok/s`)** | Cloud-managed (`24h` completion window; unpredictable queue delays) | **`1,850 tok/s/GPU`** (capped at `B=36` by `15ms ITL` SLA; random FIFO order yields `24.0%` prefix hit) | **`6,290 tok/s/GPU` (`3.40×` gain via `B=384` @ `85ms ITL` + lexicographic template sorting reaching `94.2%` prefix hit)** |
| **Daily `180B`-Token Completion Time** | `14.0 – 23.5 hours` (risks missing 08:00 AM executive BI cutoff) | `12.0 hours` (requires **`112× H200`** and degrades daytime chat tail latency) | **`7.8 hours` (completes by `06:48 AM` every morning into Apache Iceberg/Parquet)** |
| **Effective Cost (`$ / 1M Tokens`)** | **`$0.075 / 1M`** (after 50% Batch API discount = `$405,000/month`) | **`$0.045 / 1M`** (wastes latency-optimized online capacity on offline work) | **`$0.008 / 1M` (`-89.3%` vs. Cloud 50%-Off Batch API, `-82.2%` vs. Online Mode)** |
| **Dedicated GPU Fleet & 3-Year TCO** | `0` self-hosted GPUs · **`$14.58M` 3-Yr Cloud Batch Bill** | **`112× H200`** (14× 8-GPU nodes) · **`$8.82M` 3-Yr TCO** | **`16× H200` Dedicated Base (`-85.7%`) + `32× H200` Nighttime Tidal Borrow · `$1.26M` 3-Yr TCO (`$13.32M / -91.4%` saved)** |

> **Architect's Takeaway**: Even with a 50% discount, running `180B` tokens/day (`5.4T` tokens/month) on Cloud Batch APIs costs **`$14.58M` over 3 years**, while routing batch jobs into a latency-capped (`B=36, ITL ≤ 15ms`) online cluster requires **`112× H200` (`$8.82M`)**. Because offline batch jobs have no human watching tokens stream at `15ms/token`, architects can unlock a **`3.40×` single-GPU throughput multiplier (`1,850 → 6,290` tok/s/H200)** by combining **(1) Pre-Dispatch Lexicographic Template Sorting** (`ORDER BY template_id, category_id` in DuckDB/Spark before GPU dispatch, lifting RadixCache hit rate from `24.0%` to **`94.2%`** and cutting prefill FLOPs `-86.5%`), **(2) Uncapped-ITL Throughput Mode (`B=384`, `max_num_batched_tokens=16,384`, `FP8 KV`)**, and **(3) Diurnal Tidal Borrowing** (`16× H200` dedicated base + `32× H200` borrowed from the online pool for `10h` overnight), finishing all `180B` daily tokens in **`7.8 hours`** at **`$0.008/1M` tokens** and saving **`$13.32M (-91.4%)` over 3 years**.

---

## 2. Quantitative Throughput & Fleet Sizing Formulas (`180B` Tokens/Day)

1. **Why Relaxing `ITL` (`15ms → 85ms`) + Template Sorting Multiplies Throughput by `3.40×`**:
   - At `B=36` (online mode), each `70GB` FP8 weight read produces only 36 tokens, and unsorted FIFO arrival forces `76%` of `1,200`-token prompts to recompute prefill from scratch (`1,850 tok/s/H200`).
   - Sorting Parquet partitions by `template_id` raises Prefix Cache hit rate to **`94.2%`** (reducing effective prefill to `70` dynamic tokens/job), while raising `max_num_seqs` to **`B=384`** amortizes HBM weight reads across `10.7×` more sequences, delivering **`6,290 tok/s/H200` (`22.64M` tokens/GPU-hour)**.
2. **Fleet Sizing with Nighttime Tidal Borrowing**:
   - Daily compute requirement: $\frac{180\text{B tokens}}{22.64\text{M tok/GPU-h}} = \mathbf{374.2\text{ effective GPU-hours/day}}$ (with safety margin $\rho = 0.85$).
   - Borrowing **`32× H200`** from the online cluster during `22:00–08:00` plus **`16× H200`** dedicated batch GPUs provides `48× H200` overnight (`374.2 / 48 = 7.8 hours` wall-clock completion), cutting dedicated GPU purchases by **`-85.7%` (`112 → 16× H200`)**.

---

## 3. Pre-Production Checklist

- [ ] Sort input Parquet/Iceberg datasets by `(prompt_template_id, system_prompt_hash, category_id)` before feeding `SGLang / vLLM` workers (`>90%` RadixCache hit).
- [ ] Configure dedicated offline engine flags: `max_num_seqs=384`, `max_num_batched_tokens=16384`, and `kv_cache_dtype="fp8_e4m3"`.
- [ ] Partition `120M` daily rows into `10,000`-row micro-batches (`~18s` execution window) with atomic offset commits so tidal preemption loses `<15s` of work.
