# Enterprise Heterogeneous GPU Fleet Role Assignment (`B200 / H200 / H100 / L40S / MI325X`), Cross-Generation PD Disaggregation (`H100 Prefill → H200 Decode`) & `NIXL` Sizer Guide (`#921`)

> 🌐 **Language**: **[简体中文 (`enterprise-heterogeneous-gpu-pd-h100-b200-h200-mi325x-nixl-921-faq.md`)](enterprise-heterogeneous-gpu-pd-h100-b200-h200-mi325x-nixl-921-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#536`)**: **[Open Heterogeneous GPU Role Assignment, H100+H200 PD & MI325X 671B Sizer H5 Lab](../h5/heterogeneous-gpu-pd-h100-h200-mi325x-921-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-heterogeneous-gpu-pd-h100-b200-h200-mi325x-nixl-921-sizer.html](../reports/enterprise-heterogeneous-gpu-pd-h100-b200-h200-mi325x-nixl-921-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-heterogeneous-gpu-pd-h100-b200-h200-mi325x-nixl-921-cards.html](../reports/enterprise-heterogeneous-gpu-pd-h100-b200-h200-mi325x-nixl-921-cards.html)**
> 🔗 **Related Deep Dives**: [PD Disaggregation & KV RDMA Sizer (`#911`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-faq.en.md) · [Three-Watermark GPU Sizer (`#914`)](enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq.en.md)

![Enterprise Heterogeneous GPU Fleet & Cross-Generation PD Sizer Summary](../../assets/svg/enterprise-heterogeneous-gpu-pd-h100-b200-h200-mi325x-nixl-921-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Exploiting Hardware Asymmetry (`H100` Has `100%` of `H200`'s `1,979 TFLOPS` FP8 Compute!)**:
   - Because **Prefill is strictly Compute-Bound** and streams out KV blocks immediately, an `80 GB H100` executes Prefill at the exact same speed as a `141 GB H200` (`1,979 TFLOPS` FP8).
   - Assigning **`16× Legacy H100` to the Prefill pool** and buying only **`16× New H200 (4.8 TB/s)` for the Decode pool** via `NVIDIA Dynamo NIXL` cuts new H200 procurement by **`-80.0%` (`80 → 16` new GPUs)** at `700 QPS @ 16K/512`, lowering 3-year TCO from `$5.76M` to **`$2.24M` (saving `$3.52M / -61.1%`)** while maintaining `240 ms` P99 TTFT and `11.8 ms` P99 ITL.
2. **Single-Node `671B MoE` Capacity: `8× AMD MI325X (2,048 GB)` Leaves `3.66×` More Free KV Cache Than `8× H200`**:
   - After loading `671 GB` of FP8 weights, a single `8× H200` node (`1,128 GB`) retains only `288 GB` of usable KV space, whereas a single **`8× MI325X` node (`2,048 GB`) retains `1,055 GB` of usable KV Cache (`3.66×` more)**.

| Accelerator SKU | VRAM Capacity | HBM Bandwidth | FP8 / FP4 Compute | Optimal Enterprise Role Assignment |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA L40S** | `48 GB` GDDR6 | `0.86 TB/s` | `733 TFLOPS` | **Sidecar guardrails (`#909`), semantic cache/reranker (`#917`), OCR & `7B` FIM** |
| **NVIDIA H100 SXM** | `80 GB` HBM3 | `3.35 TB/s` | **`1,979 TFLOPS`** | **Dedicated Compute-Bound `Prefill` Pool (`0%` compute loss vs. H200)** |
| **NVIDIA H200 SXM** | `141 GB` HBM3e | **`4.80 TB/s`** | `1,979 TFLOPS` | **Dedicated Bandwidth-Bound `Decode` Pool** |
| **AMD Instinct MI325X** | **`256 GB` HBM3e** | **`6.00 TB/s`** | `2,614 TFLOPS` | **Single-node `671B MoE` (`1,055 GB` free KV without multi-node RDMA)** |
| **NVIDIA B200 / GB200** | `180–192 GB` | **`8.00 TB/s`** | **`4,500` FP8 / `9,000` FP4** | **High-QPS flagship `MoE` & `NVFP4` pools (`>45kW` DLC)** |

---

## ✅ 2. Pre-Production Checklist

- [ ] **Repurpose existing `H100` nodes into dedicated `Prefill` pools** and reserve new `H200 / MI325X` CapEx strictly for `Decode` pools;
- [ ] **Offload all `0.5B–8B` embedding, reranking, OCR, and guardrail models from `H200` onto `L40S`**.
