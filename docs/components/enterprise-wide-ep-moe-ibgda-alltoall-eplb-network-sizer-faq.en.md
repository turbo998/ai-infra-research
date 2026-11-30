# Enterprise Wide-EP MoE (`DeepSeek-V3/R1 671B` & `Qwen3-235B`) `116-Collective All-to-All` Latency Budget, `DeepEP IBGDA` Zero-CPU-Proxy RDMA & `EPLB` Hot-Expert Replication Sizer (`#670`)

> **Reader's Guide (3 Minutes for Key Takeaways, 10 Minutes for 116-Collective All-to-All & EPLB Math)**
> - **Interactive H5 Study Lab**: [Open `wide-ep-moe-ibgda-alltoall-eplb-network-sizer-lab.html`](../h5/wide-ep-moe-ibgda-alltoall-eplb-network-sizer-lab.html)
> - **Interactive HTML Sizer**: [Open `enterprise-wide-ep-moe-ibgda-alltoall-eplb-network-sizer.html`](../reports/enterprise-wide-ep-moe-ibgda-alltoall-eplb-network-sizer.html)
> - **7-Card 4:5 Visual Deck**: [Open `enterprise-wide-ep-moe-ibgda-alltoall-eplb-network-sizer-cards.html`](../reports/enterprise-wide-ep-moe-ibgda-alltoall-eplb-network-sizer-cards.html)
> - **中文版本**: [阅读中文版指南 (`#670`)](./enterprise-wide-ep-moe-ibgda-alltoall-eplb-network-sizer-faq.md)

![Wide-EP MoE IBGDA All-to-All & EPLB Network Sizer Summary](../../assets/svg/enterprise-wide-ep-moe-ibgda-alltoall-eplb-network-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Overview)

When deploying large sparse Mixture-of-Experts models such as **`DeepSeek-V3 / R1 671B` (`58` MoE layers, `256` routed experts, `Top-8` active per token)** across multi-node GPU clusters (`16–64× H200`), every generated token triggers **`58` `Dispatch` + `58` `Combine` = `116` `All-to-All` network collectives**. Two subtle bottlenecks destroy naive multi-node MoE deployments:

1. **Why Unoptimized `EP=32` Loses `73.7%` of Its RDMA Bandwidth (`28.5 ms P99 TPOT`, `640 tok/s/GPU`)**:
   - **Bottleneck 1 (CPU-Proxy Doorbell Latency: `35 µs × 116 = 4.06 ms/tok`)**: Standard CPU-proxied RDMA requires GPU kernels to signal host CPU proxy threads to ring NIC doorbells `116` times per token — burning `4.06 ms` before any payload crosses the wire.
   - **Bottleneck 2 (Power-Law Hot-Expert Stragglers: `3.80×` Load Skew)**: In real coding and analytical traffic, popular syntax/reasoning experts receive **`3.80×`** the average token load, forcing `31` GPUs to wait for the hottest GPU at every `Combine` barrier and dragging effective `400G RDMA` `busbw` utilization down to **`26.3%`** (`14.20 ms/tok` exposed comm).
2. **The Architecture Fix: Combine `Attention DP=32 × Expert EP=32` + `DeepEP IBGDA` (`4.2 µs` GPU-Direct NIC Doorbell) + Hierarchical `RDMA → NVLink` Forwarding + `EPLB` Hot-Expert Replication (`3.80× → 1.14×` Skew) + Two-Microbatch Overlap, Cutting Exposed Communication by `90.5%` (`14.20 → 1.35 ms/tok`), Lowering `P99 TPOT` to `10.8 ms` (`2.64×` Faster), and Boosting Compliant Throughput by `4.09×` (`640 → 2,620 tok/s/GPU`, `$0.045/1M`)!**

---

## 2. Quantitative Architecture Decision Matrix (`DeepSeek-671B FP8` on `32× H200`)

| Parallelism & Fabric Stack | Doorbell Latency | Hot-Expert Skew ($\alpha_{\text{skew}}$) | Effective RDMA `busbw` Utilization | Exposed Comm / Token | `P99 TPOT` | Compliant Throughput / GPU | Cost / `1M` Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **1. Naive Cross-Node `TP=32`** | `28.0 µs` | `1.00×` | `18.4%` | `22.40 ms` | `36.8 ms` | `480 tok/s` | `$0.245 / 1M` |
| **2. Unoptimized `EP=32` (CPU Proxy, No EPLB)** | `35.0 µs` | `3.80×` | `26.3%` | `14.20 ms` | `28.5 ms` | `640 tok/s` | `$0.184 / 1M` |
| **3. `DeepEP IBGDA + EPLB + 2-Microbatch Overlap`** | **`4.2 µs`** | **`1.14×`** | **`88.5%`** | **`1.35 ms` (`-90.5%`)** | **`10.8 ms` (`2.64×`)** | **`2,620 tok/s` (`4.09×`)** | **`$0.045 / 1M`** |

---

## 3. Pre-Production Checklist

- [ ] **Never Extend Tensor Parallelism (`TP`) Across Nodes on Sparse MoE**: Run `Attention DP` + `Expert EP` across nodes so only compact `FP8/BF16` token activations traverse RDMA.
- [ ] **Match Platform Tier to Business QPS**: Use **Cloud Managed MaaS / PTU** for `<5 QPS`, **Single-Node `8× MI325X (2 TB)` or `2× HGX H200`** for compact `10–30 QPS` private deployments, and **Multi-Node `Wide-EP (SGLang / Dynamo)` over `400G InfiniBand / Spectrum-X RoCEv2`** for `>50 QPS` enterprise hubs.
- [ ] **Activate `EPLB` Dynamic Redundant Expert Placement**: Replicate the top `8%` hottest experts across nodes using rolling 5-minute activation telemetry to bound skew below `1.15×`.
- [ ] **Enable Dual-Microbatch Compute-Communication Overlap in the Serving Engine**: Overlap Microbatch A's `MLA Attention` with Microbatch B's cross-node `All-to-All` expert routing.
