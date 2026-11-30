# Enterprise Multimodal VLM / Document-AI (`Qwen2.5-VL-72B / InternVL-2.5-78B`) Three-Stage `E-P-D` (`Encoder-Prefill-Decode`) Heterogeneous Disaggregation, `4×` Visual Token Pruning & `SHA-256` Multi-Turn Visual KV Cache Sizer (`#686`)

> **Target Persona**: Cloud & AI Infrastructure Solution Architect  
> **Core Scenario**: Capacity sizing, heterogeneous GPU selection (`NVIDIA L40S` vs. `H200`), visual token compression (`12,800 → 3,200` tokens), and multi-turn content-addressed caching for an **Enterprise Multimodal Document Intelligence, Financial OCR & Visual RAG Platform** at **`150 QPS` peak** (`96 QPS` average, `6` high-resolution 4K pages/frames + `1,200` text prompt tokens and `384` output tokens per request).  
> **Provenance**: `synthetic + anonymized_reported (independently_reproduced=false)`. All latency, throughput, RDMA payload, and TCO figures match `experiments/enterprise_vlm_epd_disaggregation_visual_token_pruning_heterogeneous_sizer/run.py` and `results.json`.

---

## ⚡ 3-Minute Executive Summary

![VLM Three-Stage E-P-D Heterogeneous Disaggregation & 4x Visual Token Pruning Architecture](../../assets/svg/enterprise-vlm-epd-disaggregation-visual-token-pruning-heterogeneous-sizer-faq-summary.svg)

| Architectural Dimension | Scheme A: Monolithic Colocated VLM (`ViT+P+D` on `H200 TP=4`, Raw `12,800` Visual Tok) | Scheme B: Pure `H200` 2-Stage PD (`ViT` on Prefill `H200`, `4×` Token Merge, No Image Cache) | **Scheme C (`#686` Recommended): 3-Stage Heterogeneous `E-P-D` (`16× L40S` Stage-E + `12× H200` Stage-P + `20× H200` Stage-D + `4×` Merge + `82.5%` `SHA-256` Visual Cache)** |
| :--- | :--- | :--- | :--- |
| **Fleet Topology at `150 QPS` Peak** | **`112× H200`** (`0× L40S`, `28` colocated `TP=4` instances) | **`64× H200`** (`36P + 28D`, `0× L40S`) | **`16× L40S (Stage-E) + 32× H200 (12P + 20D)`** (**`-71.4%` `H200` GPUs**) |
| **Visual Tokens & `FP8` KV Footprint / Req** | `12,800` visual tok (`2,187.5 MiB` `FP8` KV / `4,375 MiB` `BF16` KV) | `3,200` visual tok (`687.5 MiB` `FP8` KV) | **`3,200` visual tok** (`2×2 PixelUnshuffle + High-Freq OCR Tile Gate`, `687.5 MiB` `FP8` KV) |
| **Multi-Turn & Shared-Doc Visual Cache Hit** | `0.0%` (Stateless Base64 re-upload & full `ViT` re-encode every turn) | `22.0%` (Short text-prefix match only) | **`82.5%`** (Content-addressed `SHA-256(image_bytes \|\| tile_cfg)` L2 RDMA Embedding & KV Pool) |
| **`ViT` Encoding P99 Latency & Stall** | `185.0 ms` (Stalls colocated LLM Decode steps!) | `92.0 ms` (Occupies expensive `H200` Prefill nodes) | **`24.5 ms`** (Dedicated `L40S` pool + `82.5%` cache bypass) |
| **End-to-End Latency (`P99 TTFT` / `P99 TPOT`)** | `3,420 ms` / `64.0 ms` (Severe SLA breach) | `840 ms` / `16.4 ms` (`TTFT` exceeds `650 ms` SLA) | **`295.0 ms` (`11.59×` faster) / `12.8 ms` (`5.00×` faster)** |
| **DocVQA / ChartQA Accuracy & SLA Goodput** | `94.8%` Accuracy / **`54.2%`** Goodput | `94.3%` Accuracy / **`83.5%`** Goodput | **`94.3%` Accuracy (`-0.5 pts` only) / `99.6%` Goodput (`+45.4 pts`)** |
| **Annual & 3-Year Fully-Loaded TCO** | **`$2,425,600 / yr`** (`$7.28M` 3-Yr) | **`$1,417,984 / yr`** (`$4.25M` 3-Yr) | **`$848,320 / yr`** (`$2.54M` 3-Yr, **saving `$1,577,280/yr` / `-65.0%`**) |

---

## 🔍 Solution Architect Deep-Dive Q&A

### Q1: Why do monolithic VLM serving and even standard 2-stage PD disaggregation waste GPU budget and cause `TPOT` tail spikes on multimodal workloads? Why is **Three-Stage `E-P-D` (`Encoder – Prefill – Decode`) Heterogeneous Disaggregation** mandatory?

A multimodal VLM request executes three distinct computational phases with fundamentally mismatched hardware bottlenecks:
1. **Hardware Mismatch of Colocating the `1.2B BF16 ViT` Encoder on `H200` GPUs**:
   - The Vision Transformer (`ViT`) in `Qwen2.5-VL-72B` has only `~1.2B` parameters (`~2.4 GB` in `BF16`) and uses bidirectional non-autoregressive attention — meaning it generates **zero autoregressive KV cache**.
   - Running `ViT` inside a `4× H200` (`564 GB` HBM3e, `$83,968/yr` per replica) LLM group leaves **`138 GB` of premium HBM3e per GPU completely idle** during the `185 ms` vision encoding step while pausing ongoing LLM Decode token generation!
   - Offloading **Stage E (`ViT` Vision Encoder Pool)** onto **`NVIDIA L40S 48GB PCIe`** GPUs (`$6,380/GPU/yr` — **`3.29×` cheaper** than `H200` at `$20,992/GPU/yr`, with `285 TFLOPS` effective `BF16` compute and dedicated `NVDEC` hardware image/video decoders) eliminates the `185 ms` Decode stall and slashes vision encoding hardware cost by **`69.6%`**.
2. **Negligible `E → P` RDMA Embedding Transfer Overhead (`1.25 ms`)**:
   - After `4×` visual token compression (`3,200` visual tokens/request, each projected to `d_model = 8,192` in `BF16` = `16 KiB/token`), the `Stage-E → Stage-P` payload is:
     $$\text{Payload}_{E \to P} = 3,200 \times 8,192 \times 2\text{ Bytes} = \mathbf{50.0\text{ MiB/request}}$$
   - Over a single `400G RoCEv2 / InfiniBand` rail (`42 GB/s` effective payload bandwidth), transferring `50.0 MiB` takes just **`1.25 ms`** (`0.42%` of the `295 ms` `P99 TTFT` budget).

---

### Q2: Where is the Pareto sweet spot for Visual Token Pruning across `1.0×` (Raw Patches), `4.0×` (`2×2 PixelUnshuffle` + High-Frequency OCR Tile Gate), and `8.0×` (Aggressive Resampler)?

Six `2048×2048` document pages tokenized with raw `14×14` patches yield **`12,800` visual tokens** (`14,000` total input tokens with `1,200` text tokens):

| Visual Token Compression Tier | Ratio | Visual Tokens / Req | Total Input Tokens / Req | `FP8` KV Cache / Req (`BF16` KV) | `E → P` RDMA Payload | Full Prefill Compute / Req | `DocVQA / ChartQA` Accuracy | Architectural Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Tier 1: Raw `14×14` ViT Patches** | `1.0×` | `12,800` | `14,000` | `2,187.5 MiB` (`4,375.0 MiB`) | `200.0 MiB` | `2,016.0 TFLOPS` | `94.8%` (Baseline) | ❌ **KV & FLOPs Explosion**: `2.14 GiB` `FP8` KV per stream; unviable at high QPS. |
| **Tier 2: `2×2 PixelUnshuffle` + High-Freq OCR Tile Gate (Recommended)** | **`4.0×`** | **`3,200`** | **`4,400`** | **`687.5 MiB`** (`1,375.0 MiB`) | **`50.0 MiB`** | **`633.6 TFLOPS`** | **`94.3%` (`-0.5 pts`)** | ✅ **Enterprise Sweet Spot**: Compresses whitespace/backgrounds while preserving dense table/OCR tiles; **`-68.6%` KV memory & Prefill FLOPs**! |
| **Tier 3: Aggressive `8×` Cross-Attention Resampler (`64` Queries/Page)** | `8.0×` | `1,600` | `2,800` | `437.5 MiB` (`875.0 MiB`) | `25.0 MiB` | `403.2 TFLOPS` | `86.1%` (**`-8.7 pts` drop**) | ⛔ **Unsafe for Document OCR**: Destroys fine-print numbers and table coordinates. |

---

### Q3: Why do stateless VLM APIs suffer `0%` multi-turn image cache hits, and how does `SHA-256` Content-Addressed Visual Caching reach `82.5%` hit rate?

1. **The Stateless Base64 Re-Upload & Prefix Mismatch Trap**:
   - Standard OpenAI-compatible Vision APIs re-send raw Base64 image strings on every turn of a `4-turn` document review session, burning **`94.0 ms` of CPU JSON/Base64 parsing** per turn. Worse, if system prompts or tool outputs shift token offsets before the image, standard token-prefix caching misses `100%` of the visual tokens.
2. **Two-Tier Content-Addressed Visual Cache (`SHA-256(image_bytes || tile_cfg || vit_ver)`)**:
   - **L2 Stage-E Embedding Cache (`50.0 MiB/doc`, Position-Independent)**: Lookup takes **`0.45 ms`** at the AI Gateway. On an **`82.5%` hit**, `Stage-E` (`L40S ViT`) is completely bypassed, streaming the cached `50.0 MiB` visual embeddings directly to `Stage-P`.
   - **L2 Stage-P Visual KV Cache (`687.5 MiB/doc`, Prefix-Aligned)**: When the document stays at the head of a multi-turn session, `Stage-P` pulls the pre-computed `FP8` KV blocks via RDMA, cutting effective new Prefill tokens from `4,400` to **`1,340 tokens/req`** (`192.96 TFLOPS/req`, a **`10.45×` Prefill compute reduction** vs. raw `2,016 TFLOPS`).

---

### Q4: Step-by-Step Three-Watermark & Little's Law Hand Calculation at `150 QPS` Peak

1. **Stage E (`NVIDIA L40S 48GB`) Compute Watermark**:
   - Uncached image rate: $\text{QPS}_{\text{ViT\_miss}} = 150 \times (1 - 0.825) = \mathbf{26.25\text{ docs/s}}$.
   - Cluster `ViT` compute demand: $26.25 \times 148.0\text{ TFLOPS/doc} = \mathbf{3,885.0\text{ TFLOPS/s}}$.
   - At $285.0\text{ TFLOPS/GPU}$ effective on `L40S` and $\rho_{\max} = 0.85$:
     $$G_E = \left\lceil \frac{3,885.0}{285.0 \times 0.85} \right\rceil = \mathbf{16\times\text{L40S GPUs}} \quad (\$102,080/\text{yr})$$
2. **Stage P (`NVIDIA H200 141GB FP8`) Compute Watermark**:
   - Effective new prefill tokens/req: $3,200 \times 0.175 + 1,200 \times 0.65 = \mathbf{1,340\text{ tokens/req}}$ ($\mathbf{192.96\text{ TFLOPS/req}}$ on `72B FP8`).
   - Cluster Prefill demand: $150 \times 192.96 = \mathbf{28,944.0\text{ TFLOPS/s}} \implies \mathbf{12\times\text{H200 GPUs}}$ (`3× TP=4` instances).
3. **Stage D (`NVIDIA H200 141GB FP8`) HBM Capacity & Bandwidth Watermark (Little's Law)**:
   - Concurrent active streams: $L = 150\text{ QPS} \times 4.0\text{ s} = \mathbf{600\text{ streams}}$.
   - Total active `FP8` KV pool: $600 \times 687.5\text{ MiB} = \mathbf{412.5\text{ GB}}$.
   - Deploying **`20× H200 GPUs` (`10× TP=2` replicas, `60` streams/replica)** keeps `P99 TPOT` at **`12.8 ms`** (`5.00×` faster than monolithic) and achieves **`99.6%` SLA Goodput**.

---

## 🔗 Interactive Labs & Companion Artifacts

- 📱 **[Interactive H5 Study Lab (`docs/h5/vlm-epd-disaggregation-sizer-lab.html`)](../h5/vlm-epd-disaggregation-sizer-lab.html)**
- 🧮 **[Interactive Sizer Report (`docs/reports/enterprise-vlm-epd-disaggregation-visual-token-pruning-heterogeneous-sizer.html`)](../reports/enterprise-vlm-epd-disaggregation-visual-token-pruning-heterogeneous-sizer.html)**
- 📊 **[7-Card 4:5 Visual Benchmark Deck (`docs/reports/enterprise-vlm-epd-disaggregation-visual-token-pruning-heterogeneous-sizer-cards.html`)](../reports/enterprise-vlm-epd-disaggregation-visual-token-pruning-heterogeneous-sizer-cards.html)**
- 🧪 **[Reproducible Analytical Model (`experiments/enterprise_vlm_epd_disaggregation_visual_token_pruning_heterogeneous_sizer/run.py`)](../../experiments/enterprise_vlm_epd_disaggregation_visual_token_pruning_heterogeneous_sizer/run.py)**
