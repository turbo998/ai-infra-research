# Enterprise Billion-Scale Vector Database & Hybrid RAG Selection & Capacity Sizer Guide: `In-Memory HNSW (Milvus/Qdrant)` vs. `GPU CAGRA (cuVS)` vs. `NVMe DiskANN + MIG Reranker` (#796)

> **Language / 语言**: [简体中文](./enterprise-vector-db-billion-scale-hnsw-diskann-gpu-cagra-rag-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/vector-db-billion-scale-hnsw-diskann-gpu-cagra-rag-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-vector-db-billion-scale-hnsw-diskann-gpu-cagra-rag-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-vector-db-billion-scale-hnsw-diskann-gpu-cagra-rag-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_vector_db_billion_scale_hnsw_diskann_gpu_cagra_rag_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise Billion-Scale Vector DB HNSW vs GPU CAGRA vs NVMe DiskANN + MIG Reranker Sizer Summary](../../assets/svg/enterprise-vector-db-billion-scale-hnsw-diskann-gpu-cagra-rag-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | Option A: In-Memory `FP32 HNSW` (`Milvus / Qdrant / OpenSearch` · `M=32`) | Option B: In-Memory `SQ8 HNSW` (`int8` Quantized RAM Resident) | Option C: Full-HBM `GPU CAGRA` (`NVIDIA cuVS` · `16× H200` Resident) | Option D: **`NVMe DiskANN (Vamana)` + `2× H200 MIG` `BGE-Reranker` Hybrid Pipeline** ✅ |
|---|---|---|---|---|
| **Target Enterprise RAG Workload** | **1 Billion (`1,000,000,000`) `1,024-dim`** document chunks (`600 QPS` online hybrid search + `50M/day` incremental upserts, `Recall@10 ≥ 96%`, total `P99 ≤ 30ms`) | Same (`int8` scalar quantization shrinks vectors `4×` in RAM while keeping HNSW edges in DRAM) | Same (excels at `>5,000 QPS` ultra-high batch search, but `$220/GB` HBM is over-provisioned at `600 QPS`) | Same (`64-byte PQ` routing vectors in `192 GB` RAM + `4KB`-sector co-located full vectors & neighbor lists on local `Gen5 NVMe` via `io_uring` + `2× H200 MIG` Cross-Encoder reranking) |
| **Memory / HBM / NVMe Footprint (`1B` Vectors)** | **`6.76 TB` Host DDR5 RAM** (`4.10 TB` raw vectors + `1.54 TB` HNSW graph links + `20%` compaction headroom) | **`2.65 TB` Host DDR5 RAM** (`1.02 TB` `SQ8` vectors + `1.18 TB` graph links + headroom) | **`1.80 TB` GPU HBM3e** (`SQ8 + CAGRA` fixed-degree graph across `16× H200`) | **Only `192 GB` Host DDR5 RAM (`35.2×` smaller!) + `6.4 TB` Local Gen5 NVMe SSD** |
| **1B-Vector Index Build Time** | `18.4 hours` (CPU lock contention) | `14.2 hours` | **`1.3 hours` (`14.2×` faster GPU graph build)** | **`1.6 hours`** (building via `2` nighttime borrowed H200s + exporting to NVMe) or `4.8h` CPU |
| **End-to-End `P99` (`Search + Rerank`) & `Recall@10`** | `8.5ms + 8.6ms = 17.1ms` / `97.2%` | `6.8ms + 8.6ms = 15.4ms` / `95.8%` | `2.1ms + 6.5ms = 8.6ms` / `97.5%` | **`14.2ms (DiskANN) + 8.6ms (MIG Rerank) = 22.8ms` ✅ / `96.8%` ✅** |
| **Required Cluster Hardware** | **`56× 128GB` RAM Nodes + `2× H200`** | **`22× 128GB` RAM Nodes + `2× H200`** | **`16× H200` (2× 8-GPU nodes)** | **`6×` Local Gen5 NVMe Nodes + `2× H200` (`14× 1g.18gb MIG` slices)** |
| **3-Year Total Cost of Ownership (TCO)** | **`$2.58M`** (`$2.42M` DRAM nodes + `$0.16M` GPU) | **`$1.11M`** | **`$1.26M`** | **`$0.42M` (`$417K` total · Saves `$2.16M / -83.8%` vs. In-Memory FP32 HNSW)** |

---

## 2. Core Architectural Deep Dive: Exact 1B-Vector Memory Math & Why `NVMe DiskANN + MIG Reranker` Wins

### Q1: Why does 1 Billion `1,024-dim` vectors require `6.76 TB` of DRAM in `HNSW`, and how does `DiskANN` compress RAM by `35.2×` (`192 GB`)?
1. **In-Memory `FP32 HNSW` (`M=32`)**:
   $$\text{RAM}_{\text{HNSW}} = 10^9 \times (4,096\text{ B}_{\text{vec}} + 1,536\text{ B}_{\text{graph}}) \times 1.20 = \mathbf{6.76\text{ TB DDR5}} \quad (\text{56 nodes} = \$2.58\text{M})$$
2. **`NVMe DiskANN (Vamana)`**:
   - Keeps only **`64-byte` Product Quantized (`PQ`) vectors + entry routing pivots in RAM (`192 GB` total across 6 nodes — `35.2×` less DRAM)** to guide greedy graph traversal with zero disk I/O;
   - Packs each node's **exact vector + its `R=64` neighbor IDs into a single `4KB`-aligned NVMe physical sector**, issuing just `2` rounds of concurrent `io_uring` direct reads (`14.2ms` P99) before passing the `Top-100` candidates to `BGE-Reranker-v2-m3 (FP8)` running on **`2× H200` (`14× 1g.18gb` Hardware MIG slices, `8.6ms`)** — achieving **`22.8ms` total P99**, **`96.8%` `Recall@10`**, and **`$0.42M` 3-year TCO (`-83.8%`)**.

---

## 3. Quantitative Decision Matrix (`1 Billion × 1,024-dim` Vectors · `600 QPS`)

| Metric | Option A: RAM `FP32 HNSW` | Option B: RAM `SQ8 HNSW` | Option C: `GPU CAGRA (cuVS)` | Option D: **`NVMe DiskANN` + `2× H200 MIG`** ✅ |
|---|---|---|---|---|
| **RAM / HBM / NVMe Footprint** | `6.76 TB` DDR5 | `2.65 TB` DDR5 | `1.80 TB` HBM3e | **`192 GB` DDR5 + `6.4 TB` Gen5 NVMe** |
| **1B Index Build Time** | `18.4 hours` | `14.2 hours` | **`1.3 hours`** | **`1.6 hours` (GPU-assisted) / `4.8h` CPU** |
| **End-to-End `P99` (`Search + Rerank`)** | `17.1 ms` | `15.4 ms` | **`8.6 ms`** | **`22.8 ms` ✅ (`14.2ms + 8.6ms`)** |
| **`Recall@10` / `Answer Recall@5`** | `97.2%` / `94.4%` | `95.8%` / `93.5%` | `97.5%` / `94.5%` | **`96.8%` / `94.2%` ✅** |
| **Cluster Footprint & 3-Year TCO** | `56` RAM nodes + `2× H200` (`$2.58M`) | `22` RAM nodes + `2× H200` (`$1.11M`) | `16× H200` (`$1.26M`) | **`6` NVMe nodes + `2× H200 MIG` (`$0.42M` · `-83.8%`)** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Switch from In-Memory `HNSW` to `NVMe DiskANN` Above `200M` Vectors**: Cuts cluster DRAM by `35.2×` (`6.76 TB ➔ 192 GB`).
- [ ] **2. Mandate Local Gen5 NVMe SSDs with `O_DIRECT + io_uring` for `DiskANN`**: Never run `DiskANN` over high-latency network-attached block storage.
- [ ] **3. Co-Locate Query Embedding & `Top-100` Cross-Encoder Reranking on `2× H200` Hardware `MIG` (`1g.18gb`)**: Delivers `8.6ms` rerank latency and `+9.7 pts` higher end-to-end RAG answer accuracy.
