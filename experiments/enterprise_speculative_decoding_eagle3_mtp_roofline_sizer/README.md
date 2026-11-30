# `#678` Enterprise Speculative Decoding (`EAGLE-3 / Native MTP / Standalone Draft / Prompt Lookup`) Roofline Crossover, Batch-Size Saturation & `PD` Capacity Sizer

Reproducible analytical model evaluating **4 production decoding architectures** for **`Llama-3.3-70B-Instruct-FP8`** (`70.6 GB` weights, `160 KiB/tok` FP8 KV) on **NVIDIA H200 SXM (`141 GB`, `3.74 TB/s` effective HBM bandwidth)** under an enterprise interactive Code Copilot & Agent SLA (`160 QPS`, `4,096` input / `512` output tokens, **`P99 TPOT <= 10.0 ms`** i.e. `>= 100 tok/s/user`, **`P99 TTFT <= 350 ms`**).

## Quick Run

```bash
python experiments/enterprise_speculative_decoding_eagle3_mtp_roofline_sizer/run.py
pytest tests/test_enterprise_speculative_decoding_eagle3_mtp_roofline_sizer.py -q
```

## Key Quantitative Findings (`results.json`)

- **Why Standard `TP=2` Decode Cannot Hit `< 10 ms` TPOT**:
  - Even at `B=1`, reading `35.30 GB` of `70B-FP8` weights per GPU at `3.74 TB/s` takes **`9.44 ms`**. At `B=32`, adding `3.15 ms` KV Cache read, `2.88 ms` NVLink AllReduce, and `2.73 ms` runtime overhead yields **`18.20 ms` per step (`54.9 tok/s/user`)** — violating the `10.0 ms` SLA unless you over-provision `TP=8` (`128× H200`, `$2,130,176/yr`).
- **Why Static Standalone `8B` Draft (`γ=5`) Collapses at High Concurrency (`B=48`)**:
  - Running `5` sequential `Llama-3.1-8B-FP8` draft steps costs **`10.7 ms`**, and verifying `48 × 6 = 288` tokens pushes the target step into the **Compute-Bound Roofline (`24.9 ms`)** (`I_ridge = 307.5 tokens`), wasting **`51.2%`** of verification FLOPs and degrading `P99 TPOT` to **`15.8 ms`** (`61.4%` SLA goodput, crossover at `B > 18`).
- **Recommended Production Architecture (`Arch D`: `1-Layer EAGLE-3 / Native MTP Head` + Dynamic Batch-Aware `γ(B)` Controller on `PD-Disaggregated TP=2`)**:
  - `1.1B` feature-level draft head (`0.55 GB/GPU` on `TP=2`, **`0.52 ms/step`**) achieves $\alpha = 0.81$ acceptance and $\Omega(0.81, 4) = \mathbf{3.43\text{ tokens/step}}$ (`2.08 ms` total draft + `16.8 ms` target verify = `18.88 ms / 3.43 = 5.5 ms` P50 / **`6.8 ms` P99 TPOT** = **`147.1 tok/s/user`**, **`2.68×` faster** than standard `TP=2`).
  - Dynamic controller throttles $\gamma: 4 \to 2 \to 1 \to 0$ as batch size crosses `B = 16 / 32 / 36`, sustaining **`99.6%` SLA goodput** on just **`36× H200` (`8` Prefill + `28` Decode, `$599,112/yr`)** — saving **`92× H200` (`-71.88%` GPUs, `$1,531,064/yr`)** vs. `TP=8` over-provisioning.
