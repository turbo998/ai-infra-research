# Enterprise 100B Tokens/Day Offline/Batch LLM Token Factory, Idle Backfill & Prefix-Sorted Spot Pipeline Sizer (`#674`)

> **Language / 语言**: [简体中文](./enterprise-offline-batch-llm-token-factory-spot-backfill-sizer-faq.md) | **English** · [📱 Open Interactive H5 Study Lab](../h5/offline-batch-llm-token-factory-spot-backfill-sizer-lab.html) · [🧮 Open Interactive HTML Sizer](../reports/enterprise-offline-batch-llm-token-factory-spot-backfill-sizer.html) · [🃏 Open 7-Card 4:5 Visual Deck](../reports/enterprise-offline-batch-llm-token-factory-spot-backfill-sizer-cards.html) · [📊 Reproducible Python Model](../../experiments/enterprise_offline_batch_llm_token_factory_spot_backfill_sizer/run.py)

![Enterprise 100B Tokens/Day Offline Batch LLM Token Factory & Spot Backfill Architecture Summary](../../assets/svg/enterprise-offline-batch-llm-token-factory-spot-backfill-faq-summary.svg)

---

## 1. Executive Summary (30-Second Architect's Takeaway)

When an enterprise needs to process **100 Billion (`100B`) tokens per night** (`50M` documents/night, average `L_in = 1,600` tokens [including an `800-token` shared extraction schema/rubric + `800-token` unique document] + `L_out = 400` structured JSON output tokens = `2,000` tokens/doc) on `Llama-3.3-70B` within a strict **12-hour overnight SLA window (`20:00–08:00`)**:
1. **Why Cloud Managed Batch API (`50%` Off, Option A) Breaks the Bank & SLA**: Even at `50%` discounted batch pricing (`$0.65 / 1M Input`, `$2.20 / 1M Output`), processing `80B` input + `20B` output tokens/day costs **`$82,000/day` (`$29.93M/year`, `$0.8200 / 1M blended tokens`)**, and its best-effort `24-hour` turnaround misses the `08:00 AM` executive dashboard deadline on **`18.5%` of nights (`P99 = 21.8h`)**.
2. **Why Naive FIFO Queueing on On-Demand GPUs (`TP=4 BF16`, Option B) Wastes `71%` of Compute**: Consuming `50M` documents in random arrival order across `50` extraction templates thrashes the GPU prefix cache (**`14.2%` hit rate**) and mixes `512-token` notes with `8,192-token` contracts in the same batch (**`38.6%` length-variance bubble**). Effective throughput stalls at **`6,450 tok/s/GPU`**, requiring **`360× On-Demand H200 GPUs` (`$16,416/day`, `$5.99M/year`)**.
3. **Why Uncoordinated Spot Pools with `TP=8` & `4h` Monolithic Shards (Option C) Miss Deadlines**: Offline batch has zero interactive `TTFT` or `TPOT` constraint — running `TP=8` wastes NVLink bandwidth on unnecessary 8-way `AllReduce`, while `4-hour` uncheckpointed shards lose **`28.4%` of generated tokens** under a `4.5%/hr` Spot node preemption rate (`P99 = 15.4h`).
4. **The Recommended Architecture (Option D: Two-Stage Prefix-Length Sorter + `TP=2 FP8` High-Batch Engine + `32× H200` Free Night Backfill + `76× Spot H200` with `60s` Parquet Micro-Shards)**:
   - **Why `TP=2 FP8` Crushes `TP=8` for Offline Batch**: On `H200 (141 GB)`, `70B FP8` weights occupy only `36 GB/GPU` at `TP=2`, unlocking a **`200 GB` `FP8 KV Cache` pool per 2-GPU replica** (`B = 512` concurrent sequences, `TPOT = 88ms`). Minimizing tensor parallelism eliminates cross-GPU sync overhead and boosts raw throughput per GPU by `1.42×`.
   - **Two-Stage Offline Sorter (`Template Prefix Grouping` + `Length Bucketing`)**: Grouping by `Template_Hash` lifts prefix cache hit rate from `14.2%` to **`98.6%`** (eliminating `49.3%` of input prefill FLOPs), while sorting by `(L_in, Max_L_out)` cuts batch tail bubbles from `38.6%` to **`4.2%`**, delivering **`22,200 tok/s/GPU` (`3.44×` speedup vs. Option B)**!
   - **Free Night Backfill + `60s` Atomic Parquet Micro-Shards**: Total required fleet drops from `360` to **`108× H200 GPUs` (`-70.0%`)**; harvesting **`32× H200`** from the daytime online cluster overnight (`$0` incremental cost, covering `30.8%` of workload) leaves only **`76× Spot H200 GPUs`** to rent. Flushing `4,096-doc` (`~60s`) atomic Parquet micro-shards cuts Spot preemption waste from `28.4%` to **`0.8%`**, completing `100B` tokens in **`11.4 hours` (`99.95%` 12h SLA compliance)** at **`$1,190/day` (`$0.0119 / 1M tokens` — `68.9×` cheaper than Cloud Batch API, saving `$29.50M/year`)**!

---

## 2. Solution Architect Deep-Dive Q&A

### Q1: Why Do Online Serving Clusters Use `TP=4/8` While Offline Batch Token Factories Must Use `TP=2 FP8` (or `TP=1`)?
- **Online Serving Is HBM-Bandwidth-Bound by Per-User `TPOT <= 25ms`**: To stream `40 tok/s` to a human user, the cluster must read `70 GB` of model weights `40 times per second`, forcing `TP=4` or `TP=8` across multiple GPUs to aggregate HBM bandwidth.
- **Offline Batch Is Compute- & KV-Capacity-Bound (`Tokens/s/GPU` Is King)**: Nobody cares if a batch document takes `9s` or `35s` to decode (`TPOT = 88ms`), as long as **`B = 512` documents are decoded simultaneously in every GEMM call**, saturating Tensor Core arithmetic intensity!
- **Back-of-the-Envelope Math on `H200 (141 GB)`**:
  $$\text{Weight Memory per GPU (TP=2, FP8)} = \frac{72\text{ GB}}{2} = 36\text{ GB}, \quad \text{Available FP8 KV Pool per Pair} = 2 \times (141 - 36 - 5) = 200\text{ GB}$$
  At `160 KB/token` across a `TP=2` pair (`Llama-3.3-70B` GQA-8 in `FP8`), `200 GB` holds **`1.25 Million` KV tokens** (`512` concurrent `2,000-token` sequences) with only 2-GPU NVLink reduction overhead!

### Q2: How Does Two-Stage Offline Sorting Multiply Per-GPU Throughput by `3.44×`?
1. **Stage 1 — Template/Rubric Prefix Grouping (`GROUP BY Template_Hash`)**: Routing all `1,000,000` documents of each extraction schema consecutively to sticky `TP=2` workers raises prefix cache hit rate from **`14.2%` to `98.6%`**, avoiding `800` tokens of redundant prefill compute on `99.999%` of requests.
2. **Stage 2 — Intra-Template Length Bucketing (`ORDER BY Bucket(L_in), Est_L_out`)**: Grouping `512` documents of matching input/output lengths into each micro-shard reduces batch tail padding bubbles from **`38.6%` to `4.2%`**.

### Q3: How Do `60-Second` Atomic Parquet Micro-Shards Reduce Spot Preemption Waste from `28.4%` to `0.8%`?
- Slicing `50M` documents into **`12,207` micro-shards of `4,096` documents each** means a single `TP=2` H200 pair (`44,400 tok/s`) completes one micro-shard every **`~60 seconds`** and writes an immutable `shard_id=XXXXX.parquet` file to S3/Blob.
- When a cloud Spot `SIGTERM` (`30–120s` grace notice) arrives, at most `30 seconds` of average in-flight generation is lost (**`0.8%` waste** vs. `28.4%` for `4-hour` monolithic shards).

---

## 3. Quantitative Architecture Decision Matrix (`100B Tokens/Day` · `Llama-3.3-70B` · `12h` SLA)

| Metric / Dimension | Option A: Cloud Managed Batch API (`50%` Off) | Option B: Naive FIFO On-Demand (`TP=4 BF16`) | Option C: Uncoordinated Spot (`TP=8 FP8`, `4h` Shards) | Option D: Prefix-Sorted `TP=2 FP8` + `32-GPU` Backfill + `60s` Spot Shards (Recommended) |
| :--- | :--- | :--- | :--- | :--- |
| **Parallelism & Precision** | Managed Serverless Batch (`24h` window) | `TP=4 BF16` (Random FIFO order) | `TP=8 FP8` (`4h` monolithic shards) | **`TP=2 FP8` (`200 GB` KV pool, `B=512`)** |
| **Prefix Cache Hit Rate** | `50.0%` (billed discount) | `14.2%` (50-template cache thrash) | `42.0%` | **`98.6%` (Stage-1 Template Grouping)** |
| **Length-Variance Bubble** | `0.0%` | `38.6%` (short/long doc mix) | `24.5%` | **`4.2%` (Stage-2 Length Bucketing)** |
| **Spot Preemption Waste** | `0.0%` | `0.0%` (expensive On-Demand) | `28.4%` (uncheckpointed `4h` shard) | **`0.8%` (`60s / 4,096-doc` Parquet flush)** |
| **Effective `tok/s/GPU`** | Managed | `6,450 tok/s/GPU` (`1.00×`) | `9,850 tok/s/GPU` (`1.53×`) | **`22,200 tok/s/GPU` (`3.44×` speedup)** |
| **Total GPUs (Rented GPUs)** | `0` (Serverless) | `360× H200` (`360` On-Demand) | `240× H200` (`240` Spot) | **`108× H200` (`32` Free Backfill + `76` Spot)** |
| **P99 Completion Time (`<=12h`)** | `21.80 hours` ❌ (`81.5%` SLA) | `11.96 hours` ✅ | `15.40 hours` ❌ (`85.8%` SLA) | **`11.40 hours` ✅ (`99.95%` SLA)** |
| **Blended Cost (`/ 1M Tokens`)** | `$0.8200 / 1M` | `$0.1642 / 1M` | `$0.0354 / 1M` | **`$0.0119 / 1M` (`-98.55%` vs. Option A)** |
| **Daily / Annual Total Cost** | `$82,000/day` · **`$29.93M/yr`** | `$16,416/day` · **`$5.99M/yr`** | `$3,540/day` · **`$1.29M/yr`** | **`$1,190/day` · `$434.4K/yr` (`$29.50M/yr` saved)** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **Right-Size Tensor Parallelism to `TP=2 FP8` (`H200`) or `TP=4 FP8` (`H100`)**: Never copy online `TP=8` configs into offline batch factories; maximize KV Cache memory and batch size (`B = 512`).
- [ ] **Enforce Upstream Two-Stage Sorting (`Template_Hash`, `Length_Bucket`)**: Sort daily Parquet input tables in Spark/Ray before dispatching micro-shards to vLLM/SGLang workers.
- [ ] **60-Second Idempotent Parquet Checkpointing**: Size each micro-shard to `4,096` documents (`~60s` per `TP=2` worker) and commit atomically to object storage.
- [ ] **Automated `07:30 AM` Graceful Drain for Daytime Backfill GPUs**: Stop assigning new micro-shards to the `32` borrowed online GPUs `30 minutes` before morning traffic ramps up.
