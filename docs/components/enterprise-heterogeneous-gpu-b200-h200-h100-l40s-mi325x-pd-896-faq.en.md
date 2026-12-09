# Enterprise Heterogeneous GPU Fleet Role Assignment (`B200 180GB / H200 141GB / H100 80GB / L40S 48GB / AMD MI325X 256GB`), Cross-Generation PD Disaggregation (`H100 Prefill → H200 Decode`) & Single-Node `8×MI325X` `671B MoE` Sizer (`#896`)

> 🌐 **Language**: **[简体中文 (`enterprise-heterogeneous-gpu-b200-h200-h100-l40s-mi325x-pd-896-faq.md`)](enterprise-heterogeneous-gpu-b200-h200-h100-l40s-mi325x-pd-896-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#511`)**: **[Open 5-GPU Spec Matrix, Cross-Gen H100→H200 PD & MI325X Sizer H5 Lab](../h5/heterogeneous-gpu-b200-h200-h100-l40s-mi325x-896-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-heterogeneous-gpu-b200-h200-h100-l40s-mi325x-pd-896-sizer.html](../reports/enterprise-heterogeneous-gpu-b200-h200-h100-l40s-mi325x-pd-896-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-heterogeneous-gpu-b200-h200-h100-l40s-mi325x-pd-896-cards.html](../reports/enterprise-heterogeneous-gpu-b200-h200-h100-l40s-mi325x-pd-896-cards.html)**
> 🔗 **Related Deep Dives**: [PD Disaggregation (`#890`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq.en.md) · [3-Watermark GPU Sizer (`#893`)](enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-faq.en.md) · [Platform TCO & 5 Gateways (`#894`)](enterprise-ai-platform-paygo-ptu-k8s-gateway-breakthrough-radar-894-faq.en.md)

![Enterprise Heterogeneous GPU Fleet B200/H200/H100/L40S/MI325X & Cross-Gen PD Summary](../../assets/svg/enterprise-heterogeneous-gpu-b200-h200-h100-l40s-mi325x-pd-896-faq-summary.svg)

---

## 📌 Executive Summary (3-Minute Takeaways)

1. **`H100 SXM (80GB)` Has Identical FP8 Compute (`1,979 TFLOPS`) to `H200 SXM (141GB)`**:
   - Instead of retiring existing `H100` nodes when upgrading to `H200`, assign **`16× Legacy H100` to Compute-Bound Prefill (`TP=4`)** and purchase only **`16× New H200` for Bandwidth-Bound Decode (`TP=8`)**. Connected via **`NIXL / Mooncake` zero-copy KV head remapping**, this cuts new `H200` purchases by **`-80.0%` (`80 → 16× H200`, reducing 3-year TCO from `$5.76M` to `$2.24M` and saving `$3.52M`)** while maintaining `240 ms` `P99 TTFT` and `11.8 ms` `P99 ITL`.
2. **Single-Node `8× AMD MI325X (2,048 GB HBM3e @ 6.0 TB/s)` Fits Full `671B FP8` with `1,055 GB` Free KV Headroom**:
   - Eliminates the 2-node network split required on `8× H100 (640 GB)` and provides **`3.66×` more net KV capacity** than a single `8× H200 (1,128 GB)` node (`288 GB` free KV).
3. **Offload Sidecar Models (`Embedding / Reranker / ViT / 7B FIM / Guardrails`) onto `L40S 48GB PCIe` (`$25K/3yr`, `TP=1`)**.

| GPU SKU | Memory & Type | HBM Bandwidth | FP8 / FP4 Compute | Intra-Node Fabric | 3-Yr TCO/GPU | Optimal Enterprise Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA L40S** | `48 GB GDDR6` | `864 GB/s` | `733 TFLOPS (FP8)` | PCIe Gen4 (`64 GB/s`, No NVLink) | **`~$25K`** | **Sidecar Tier (`TP=1`)**: Embedding, Reranker, ViT, 7B FIM, Guardrails |
| **NVIDIA H100 SXM5** | `80 GB HBM3` | `3.35 TB/s` | **`1,979 TFLOPS (FP8)`** | NVLink 4 (`900 GB/s`) | `~$56K` | **Dedicated Prefill Pool (`Stage-P`)**: Matches H200 FP8 TFLOPS 1:1 |
| **NVIDIA H200 SXM5** | `141 GB HBM3e` | **`4.80 TB/s`** | **`1,979 TFLOPS (FP8)`** | NVLink 4 (`900 GB/s`) | `~$72K` | **Dedicated Decode Pool (`Stage-D`)** & Air-Cooled Workhorse |
| **AMD MI325X** | **`256 GB HBM3e`** | **`6.00 TB/s`** | `2,614 TFLOPS (FP8)` | Infinity Fabric (`896 GB/s`) | `~$68K` | **Single-Node `671B MoE` / `405B` High-KV Decode Pool (`1,055 GB` Free KV)** |
| **NVIDIA B200** | `180–192 GB HBM3e` | **`8.00 TB/s`** | **`4,500 FP8 / 9,000 FP4`** | NVLink 5 (`1,800 GB/s`) | `~$108K` | **Ultra-Dense `NVFP4` Serving (`<6ms` ITL) & Frontier Training** |

---

## ✅ Production Readiness Checklist

- [ ] **Never run `TP > 2` on `L40S`** (no NVLink); use `TP=1` data-parallel replicas;
- [ ] **Repurpose existing `H100` nodes as dedicated Prefill pools** paired with `H200 / MI325X` Decode pools over `NIXL / Mooncake`;
- [ ] **Use single-node `8× MI325X` (`2,048 GB`) or `8× H200` (`1,128 GB`)** to avoid cross-node `TP` splits on `405B / 671B` models.
