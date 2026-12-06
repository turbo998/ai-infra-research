# Next-Gen Rack-Scale SuperPod vs. 8-GPU Node Selection & Capacity Sizing Guide: `NVIDIA GB200/GB300 NVL72 (72-GPU NVLink 1.8TB/s + NVFP4)` vs. `8-GPU H200/B200 Nodes` for `671B/1T+` Sparse MoE Inference

> **Language / 语言**: [简体中文](./enterprise-gb200-gb300-nvl72-vs-h200-b200-rack-scale-moe-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/gb200-gb300-nvl72-vs-h200-b200-rack-scale-moe-lab.html) · [🧮 HTML Interactive Sizer](../reports/enterprise-gb200-gb300-nvl72-vs-h200-b200-rack-scale-moe-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-gb200-gb300-nvl72-vs-h200-b200-rack-scale-moe-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_gb200_gb300_nvl72_vs_h200_b200_rack_scale_moe_sizer/README.md)

![Next-Gen Rack-Scale GB200/GB300 NVL72 vs 8-GPU H200/B200 MoE Summary](../../assets/svg/enterprise-gb200-gb300-nvl72-vs-h200-b200-rack-scale-moe-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Read)

| Dimension | Option A: Legacy `8-GPU H200 SXM` Cluster (`16 Nodes = 128× H200` · Cross-Node `400G RoCEv2/IB` `EP=32/64`) | Option B: Standard `8-GPU HGX B200` Cluster (`8 Nodes = 64× B200` · 8-GPU NVLink5 + Cross-Node RDMA) | Option C (Recommended for Large-Scale MoE): **`NVIDIA GB200 / GB300 NVL72` Rack-Scale SuperPod (`72-GPU 1.8 TB/s NVLink Domain + NVFP4 + 17TB Grace LPDDR5X`)** |
| :--- | :--- | :--- | :--- |
| **Target Scenario** | Air-cooled data centers (`<45 kW/rack`), `<350 QPS` workloads, or `≤70B` Dense models | Facilities lacking `130 kW` rack liquid cooling that still want Blackwell `NVFP4` compute | **Flagship enterprise AI factories running `DeepSeek-671B / Kimi-K2 / 1T+ MoE` reasoning & agents (`1,200 QPS` peak, `120–132 kW/rack` DLC or Cloud `ND GB200 v6`)** |
| **MoE `All-to-All` Dispatch Bottleneck** | **Cross-node NIC bottleneck (`50 GB/s/GPU`)**: `EP=32` across 4 nodes adds `480 μs/layer` stall (`42%` of decode time) | Fast intra-node (`8 GPUs`), but `EP > 8` still drops to `50–100 GB/s` scale-out NICs | **All `72` GPUs sit inside one `1.8 TB/s/GPU` (`130 TB/s` rack) copper NVLink domain! `EP=36/72` latency drops `14.1×` (`480 → 34 μs`)** |
| **Effective MoE Throughput / GPU** | **`1,850 tok/s/GPU`** (`FP8`, throttled by cross-node RDMA `All-to-All` + `4.8 TB/s` HBM3e) | `3,950 tok/s/GPU` (`2.14×` over H200) | **`8,450 tok/s/GPU` (`4.57×` over H200 via `NVFP4` 4-bit micro-scaling + `8.0 TB/s` HBM3e + rack-scale Wide-EP)** |
| **Decode Tail Latency (`P99 ITL`)** | `16.8 ms/tok` (`59.5 tok/s`; a 3,000-token `<think>` chain takes `50.4s`) | `11.2 ms/tok` (`89.3 tok/s`) | **`6.8 ms/tok` (`147.0 tok/s`, `2.47×` faster; 3,000-token reasoning finishes in `20.4s`)** |
| **Fleet for `1,200 QPS` & 3-Year TCO** | **`128× H200`** (16 nodes) · **`$10.08M` 3-Yr TCO** (`$0.048 / 1M`) | **`64× B200`** (8 nodes) · **`$6.72M` 3-Yr TCO** (`$0.032 / 1M`) | **`36× GB200 GPUs` (Half an `NVL72` rack, `-71.9%` GPUs) · `$3.96M` 3-Yr TCO (`$0.019 / 1M`, saving `$6.12M / -60.7%`)** |

> **Architect's Takeaway**: On `256`-expert Sparse MoE models (`DeepSeek-671B` / `1T+ MoE`), traditional 8-GPU servers face the **Batch Sparsity Dilution Paradox**: achieving high Tensor Core arithmetic intensity ($\ge 32$ tokens per routed expert) requires a global batch size of $B_{\text{global}} \ge 1,024$ spread across `32–64` GPUs (`Wide-EP`). On 8-GPU `H200` nodes, `EP=32` forces every layer's `All-to-All` token dispatch across `50 GB/s` (`400G RoCEv2/IB`) NICs—an **`18×` bandwidth drop** from intra-node NVLink. **`NVIDIA GB200 / GB300 NVL72`** eliminates this wall by uniting **72 Blackwell GPUs over a `1.8 TB/s/GPU` (`130 TB/s` aggregate) copper NVLink5 backplane** (`All-to-All` latency cut **`14.1×` from `480μs` to `34μs`**), halving model footprint via **`NVFP4` (`671 → 336 GB`)**, and attaching **`17 TB` of `900 GB/s` NVLink-C2C Grace LPDDR5X memory** for zero-NIC KV cache paging—delivering **`4.57×` higher throughput per GPU (`8,450 vs. 1,850 tok/s`)**, cutting `P99 ITL` to **`6.8ms`**, and reducing 3-year TCO for `1,200 QPS` by **`-60.7%` (`$10.08M → $3.96M`)**.

---

## 2. Quantitative 3-Watermark Sizing Math (`671B MoE` @ `1,200 QPS`)

1. **Watermark 1 — VRAM Capacity (`NVFP4` vs. `FP8`)**:
   - `671B` in `NVFP4` (4-bit E2M1 + FP8 micro-block scales) occupies **`336 GB`** (vs. `671 GB` in FP8). Across `36× B200` GPUs (`36 × 192 GB = 6,912 GB` HBM3e), weights consume only **`9.3 GB/GPU`**, leaving `>170 GB/GPU` HBM3e plus `8.6 TB` of `900 GB/s` Grace LPDDR5X for KV cache.
2. **Watermark 2 — `P99 ITL` Latency (`16.8ms → 6.8ms`)**:
   - Replacing `50 GB/s` cross-node RDMA (`6.4ms` cumulative MoE `All-to-All` across 61 layers) with `1.8 TB/s` NVLink5 copper backplane (`1.6ms`) and `8.0 TB/s` HBM3e (`3.8ms` weight read) cuts `P99 ITL` from `16.8ms` to **`6.8ms` (`147.0 tok/s`)**.
3. **Watermark 3 — Fleet & 3-Year TCO (`128× H200 → 36× GB200`)**:
   - At `8,450 tok/s/GPU` (`4.57×` over H200's `1,850 tok/s/GPU`), `36× GB200 GPUs` (half an `NVL72` rack at `$110K`/GPU 3-yr TCO including DLC cooling) cost **`$3.96M` vs. `$10.08M` for `128× H200` (`-$6.12M / -60.7%`)**.

---

## 3. Pre-Production Checklist

- [ ] Verify facility readiness for `120–132 kW/rack` Direct-to-Chip Liquid Cooling (DLC) and `1,500 kg/m²` floor loading before ordering on-prem `NVL72` racks; otherwise use cloud `ND GB200 v6` or `8-GPU H200/B200` nodes.
- [ ] Partition a 72-GPU rack into **`2 × 32-GPU` logical Wide-EP serving groups + `8-GPU` (`2` compute trays) dynamic hot-spare** so single-tray maintenance never takes down the entire rack.
- [ ] Keep MoE router gating layers and attention `Q/K/V` projections in `FP8/BF16` while quantizing expert FFNs to `NVFP4` (`<0.3%` accuracy delta).
