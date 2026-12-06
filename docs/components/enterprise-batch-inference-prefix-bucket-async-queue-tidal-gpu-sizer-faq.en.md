# Enterprise LLM Batch Inference: Global Prefix-Tree Sorting, 2D Length Bucketing, Async Queue Offloading & Nighttime Tidal GPU Sizer (#822)

> **Executive Summary (3-Minute Read)**: Across enterprise AI platforms, **`45%–60%` of daily token volume (`1.2B tokens/day`) originates from non-interactive batch workloads** (contract compliance sweeps, CRM enrichment, catalog localization, call-center QA). When developers **fire these batch jobs directly against synchronous real-time online serving pools during daytime business hours**, strict interactive SLAs (`P99 TTFT < 800ms`, `ITL < 25ms`) cap batch density at $B \le 24$ (`1,420 tok/s/GPU`), random FIFO arrival thrashes KV Prefix Cache hit rates down to **`21.5%`**, and morning ETL spikes trigger `HTTP 429` outages—forcing enterprises to provision **`96× H200` GPUs (`$6.91M` 3-year TCO, `$0.0432/1M` tokens)**. By architecting a **3-Stage Offline Batch Inference Engine**—(1) **SLA Disaggregation via Async Batch Queues (`1h / 24h` window)** relaxing ITL to `180ms` to unlock $B=192\text{–}256$, (2) **Global Radix Prefix-Tree Sorting (`94.2%` KV Prefix Cache hit across shared rubrics/documents) + 2D Input/Output Length Bucketing (`<3.5%` straggler waste, boosting per-GPU throughput `3.85×` to `5,467 tok/s`)**, and (3) **Nighttime Tidal GPU Offloading (`68%` of daily batch volume drained at `$0` hardware cost on off-peak online GPUs between `22:00–07:00`)**—enterprises shrink dedicated batch hardware from `96× H200` to **`16× H200` (`-83.3%`)**, cut batch unit cost to **`$0.0068 / 1M` tokens (`-84.3%`)**, and save **`$5.76M` over 3 years**.

![Enterprise Batch Inference Prefix-Tree Sorting, Length Bucketing & Tidal GPU Architecture](../../assets/svg/enterprise-batch-inference-prefix-bucket-async-queue-tidal-gpu-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (Architect's Quick-Glance Matrix)

| Dimension | ⛔ Synchronous Online Pool FIFO Mix (Baseline) | ⚠️ Dedicated Async Queue (Unsorted FIFO) | ✅ Async Queue + Global Prefix Sort + 2D Length Buckets + Tidal Pool (Target) | Architectural Gain & Operating Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **Effective Batch Size & MFU** | $B \le 24$ (`28.0%` MFU, capped by `25ms` ITL) | $B = 128$ (heavy straggler padding) | **$B = 192\text{–}256$ (`68.5%` MFU, relaxed `180ms` ITL)** | Saturates HBM bandwidth & Tensor Cores |
| **KV Prefix Cache Hit Rate** | `21.5%` (random arrival evicts shared templates) | `28.0%` | **`94.2%` (lexicographic Radix Trie sort groups shared rubrics/docs)** | **`-92.6%` redundant prefill compute** |
| **Straggler Padding Waste** | `38.4%` (`500`-tok & `32K`-tok mixed) | `34.0%` | **`3.5%` (2D `Input_Len × Predicted_Output_Len` buckets)** | Eliminates batch tail blocking |
| **Throughput / H200 GPU** | `1,420 tok/s` | `2,850 tok/s` | **`5,467 tok/s` (`3.85×` per-GPU throughput speedup)** | `3.85×` more tokens per GPU hour |
| **Unit Cost (`$/1M` Tokens)** | `$0.0432 / 1M` | `$0.0215 / 1M` | **`$0.0068 / 1M` (`-84.3%` via `68%` nighttime tidal offload)** | `68%` cheaper than cloud 50%-off Batch APIs |
| **Dedicated Fleet & 3-Yr TCO** | **`96× H200`** (**`$6.91M`** 3-Yr TCO) | `48× H200` (`$3.46M` 3-Yr TCO) | **`16× H200` Dedicated + Tidal (`$1.15M` 3-Yr TCO)** | **`-$5.76M` net savings (`-83.3%` GPUs)** |

---

## 2. Deep-Dive Q&A for Cloud & AI Solution Architects

### Q1: How does Global Lexicographic / Radix Prefix-Tree Sorting lift batch KV Cache hit rates from `21.5%` to `94.2%`?
* Enterprise batch jobs repeatedly apply shared `8K`-token compliance rubrics across 50,000 contracts or ask 30 extraction questions against the same `24K`-token earnings report. Under FIFO arrival, different templates interleave and evict each other from HBM.
* By buffering queued jobs in 5-minute windows and sorting requests in **Radix Trie DFS order by `Prompt Token IDs`**, all tasks sharing a system rubric or document prefix execute consecutively on the same GPU—computing the `24K` document prefill **exactly once** (`94.2%` KV hit).

### Q2: How does combining 2D Length Bucketing with Nighttime Tidal GPU Reclamation cut dedicated batch GPUs by `-83.3%` (`96 → 16× H200`)?
* Grouping requests into $4 \times 3$ `(input_length, predicted_output_length)` buckets reduces straggler waste from `38.4%` to **`3.5%`**, multiplying per-GPU throughput **`3.85×` (`1,420 → 5,467 tok/s`)**.
* Draining **`68%` of daily batch volume (`24h SLA`)** on idle nighttime online inference GPUs (`22:00–07:00`) leaves only `32%` (`1h near-real-time SLA`) requiring a **`16× H200` dedicated batch pool**.

---

## 3. Mathematical Capacity Model & Architecture Comparison

$$\text{TPS}_{\text{Batch, GPU}} = 1,420 \times \underbrace{2.15}_{\text{Large Batch}} \times \underbrace{1.48}_{\text{Prefix Sort}} \times \underbrace{1.21}_{\text{2D Bucket}} = \mathbf{5,467\text{ tok/s/GPU}} \implies \mathbf{16\times\text{H200 Dedicated}} \quad (\text{vs. } 96\times\text{H200, }-83.3\%)$$

| Architecture Option | Throughput / H200 | KV Prefix Hit Rate | Straggler Waste | Cost / 1M Tokens | Dedicated GPUs | 3-Year TCO |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A. Synchronous Online Pool Mix** | `1,420 tok/s` | `21.5%` | `38.4%` | `$0.0432` | `96× H200` | `$6.91M` |
| **B. Unsorted FIFO Async Queue** | `2,850 tok/s` | `28.0%` | `34.0%` | `$0.0215` | `48× H200` | `$3.46M` |
| **C. Cloud 50%-Off Managed Batch API** | Cloud-managed | Variable | N/A | `$0.0216` | `0` (Cloud OpEx) | `$2.84M` |
| **D. Prefix-Sorted + 2D Bucket + Tidal (Target)** | **`5,467 tok/s` (`3.85×`)** | **`94.2%`** | **`3.5%`** | **`$0.0068` (`-84.3%`)** | **`16× H200` (`-83.3%`)** | **`$1.15M` (`-$5.76M`)** |

---

## 4. Production Go-Live Checklist & Companion Tools

- [ ] **Isolate Batch ETL Traffic onto `/v1/batches` Async Endpoints** and incentivize business units with an `80%` internal FinOps chargeback discount for `24h` tidal queues.
- [ ] **Enable Radix Prefix-Tree Sorting & 2D Length Bucketing** inside the batch dispatcher before assigning micro-batches to vLLM/SGLang workers.
- 📱 **Interactive H5 Learning Lab**: [`docs/h5/batch-inference-prefix-bucket-tidal-gpu-lab.html`](../h5/batch-inference-prefix-bucket-tidal-gpu-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-batch-inference-prefix-bucket-async-queue-tidal-gpu-sizer.html`](../reports/enterprise-batch-inference-prefix-bucket-async-queue-tidal-gpu-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-batch-inference-prefix-bucket-async-queue-tidal-gpu-sizer-cards.html`](../reports/enterprise-batch-inference-prefix-bucket-async-queue-tidal-gpu-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_batch_inference_prefix_bucket_async_queue_tidal_gpu_sizer/run.py`](../../experiments/enterprise_batch_inference_prefix_bucket_async_queue_tidal_gpu_sizer/run.py)
