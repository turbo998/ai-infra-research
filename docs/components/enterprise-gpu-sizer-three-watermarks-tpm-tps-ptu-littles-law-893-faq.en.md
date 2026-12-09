# Enterprise GPU Capacity Sizer (`Three-Watermark Law`), `TPM / TPS / Cloud PTU` Exact Conversion, `Little's Law` Concurrency & 5-Scenario SLA Playbook (`#893`)

> 🌐 **Language**: **[简体中文 (`enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-faq.md`)](enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#508`)**: **[Open 3-Watermark GPU Sizer, TPM/TPS/PTU Converter & 5-Scenario SLA H5 Lab](../h5/gpu-sizer-three-watermarks-tpm-tps-ptu-893-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-sizer.html](../reports/enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-sizer.html)** · **🃏 7-Card 4:5 Visual Deck**: **[enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-cards.html](../reports/enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-cards.html)**
> 🔗 **Related Deep Dives**: [PD Disaggregation & KV RDMA Math (`#890`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq.en.md) · [TP/PP/DP/EP Parallelism (`#891`)](enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-faq.en.md) · [NVLink vs. IB/RoCEv2 Fabric (`#892`)](enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-faq.en.md)

![Enterprise Three-Watermark GPU Sizer, TPM/TPS/PTU Math & Little's Law Summary](../../assets/svg/enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-faq-summary.svg)

---

## 📌 Executive Summary (3-Minute Takeaways)

1. **The Three-Watermark Sizing Law: $N_{\text{GPU}} = \max\left(N_{\text{mem}}, N_{\text{bw}}, N_{\text{comp}}\right)$**:
   - **Watermark ① (HBM Capacity $N_{\text{mem}}$)**: Weights + **Little's Law In-Flight KV Cache ($B_{\text{active}} = \text{QPS} \times \text{E2EL}$)** + `15%` runtime/activation headroom (`85%` HBM ceiling).
   - **Watermark ② (HBM Bandwidth $N_{\text{bw}}$)**: Aggregate HBM bandwidth required to sweep active weights + in-flight KV within target $\text{TPOT}_{\text{SLA}}$ (`13.8 ms`).
   - **Watermark ③ (Compute Throughput $N_{\text{comp}}$)**: Total FP8/NVFP4 FLOPs/s needed for uncached prompt Prefill + Decode tokens.
2. **Never Confuse Single-Stream Speed ($1/\text{TPOT}$), Cluster TPS, and Cloud Normalized PTU**:
   - Cloud Provisioned Throughput (`Azure AI Foundry PTU / AWS Bedrock / Alibaba Bailian`) weights **`1` Output Token = `4.0×` Uncached Input Tokens** and discounts **Cached Prefix Input Tokens by `80%` (`0.20×` weight)**. Lifting Prefix Cache hit rate to `82%` slashes required PTUs from `768 PTUs` to **`333 PTUs` (`-56.6%` cloud spend)**.
3. **Production Sizing Benchmark (`400 QPS @ 8K In / 512 Out`)**: Combining **`MLA FP8` (`35.14 KB/tok` vs. `163.84 KB/tok` GQA-8) + `82%` Prefix Cache + Fast/Slow Lane Isolation** compresses the governing watermark to $\max(N_{\text{mem}}=32, N_{\text{bw}}=40, N_{\text{comp}}=28) = \mathbf{40\times\text{H200}}$ (down from `96× H200`, **saving `56` GPUs / `-$4.03M` over 3 years**).

| Core Sizing Metric (`400 QPS` · `8,192 In / 512 Out` · `SLA: TTFT ≤ 400ms, ITL ≤ 15ms`) | ⛔ Unoptimized Baseline (`GQA-8` + Uncached + Mixed CoT) | ☁️ Cloud Managed PTU (`82%` Prompt Cache Discount) | ✅ Self-Hosted 3-Watermark Target (`40× H200` + `MLA FP8` + `82%` Cache) | Architectural Impact |
| :--- | :--- | :--- | :--- | :--- |
| **Little's Law In-Flight Sessions ($B_{\text{active}}$)** | `1,840` (head-of-line blocked by CoT tails) | `3,012` (managed) | **`2,936` (`E2EL = 7.34s` fast lane + isolated CoT lane)** | **Zero head-of-line blocking** |
| **Active KV Cache Footprint ($M_{\text{KV}}$)** | `2,568 GB` | Cloud managed | **`445.6 GB` (`MLA FP8 35.14 KB/tok`, `-82.6%`)** | **`4.66×` KV compression** |
| **Normalized Cloud Throughput & PTUs** | `230.4M TPM` (**`768 PTUs`** = `$6.64M/3yr`) | **`99.9M Weighted TPM` (`333 PTUs` = `$2.88M/3yr`)** | Serves `99.9M Weighted TPM` at `99.6%` Goodput | **`-56.6%` PTUs via Prefix Cache** |
| **Three-Watermark Fleet $(N_{\text{mem}}, N_{\text{bw}}, N_{\text{comp}})$** | `max(96, 72, 88) = 96× H200` (**`$6.91M`**) | `333 PTUs` | **`max(32, 40, 28) = 40× H200` (`$2.88M`, Bandwidth-bound)** | **Saves `56× H200` (`-58.3%` / `-$4.03M`)** |

---

## Q1: Step-by-Step Hand Math for the Three Watermarks & Cloud PTUs

$$\text{E2EL} = \text{TTFT} + S_{\text{out}} \times \text{TPOT} = 0.27\text{ s} + 512 \times 0.0138\text{ s} = \mathbf{7.34\text{ s}}, \qquad B_{\text{active}} = \text{QPS} \times \text{E2EL} = 400 \times 7.34 = \mathbf{2,936}$$

$$\text{TPM}_{\text{norm}} = 60 \times \text{QPS} \times \left[S_{\text{in}}(1 - r_{\text{hit}}) + 0.20 \cdot S_{\text{in}} r_{\text{hit}} + 4.0 \cdot S_{\text{out}}\right] = \mathbf{99.9\text{M Weighted TPM}} \implies \mathbf{333\text{ PTUs}}$$

---

## Q2: 5-Scenario Enterprise SLA Reference Matrix

| Scenario | Typical $S_{\text{in}} / S_{\text{out}}$ | `P99 TTFT` SLA | `P99 ITL` SLA | Governing Watermark & Architecture |
| :--- | :--- | :--- | :--- | :--- |
| **1. Real-Time Voice Agent** | `1.5K / 80` | **`≤ 280 ms`** | **`≤ 14 ms`** | **Bandwidth-Bound ($N_{\text{bw}}$)**: `Thinker-Talker` dual-brain + `12.5Hz` codec |
| **2. IDE Coding FIM** | `2K / 48` | **`≤ 165 ms`** | **`≤ 8 ms`** | **Latency-Bound**: `7B/14B FP8 + EAGLE-3/PLD` on `L40S / H200` |
| **3. Enterprise RAG Chat** | `8K–16K / 512` | **`≤ 500 ms`** | **`≤ 18 ms`** | **Balanced ($N_{\text{bw}} \approx N_{\text{comp}}$)**: `PD Disaggregation` + `Radix Prefix Cache` |
| **4. Deep Reasoning `<think>` CoT** | `16K / 4,096` | `≤ 1,500 ms` | `≤ 22 ms` | **Memory-Bound ($N_{\text{mem}}$)**: Dedicated CoT pool + `MLA FP8` + `MTP` |
| **5. Async Nightly Batch / Judge** | `8K / 1,024` | Queue-based | Maximize `TPS / $` | **Throughput-Bound**: Global Prefix-Tree sorting on `$0` nighttime tidal GPUs |

---

## ✅ Production Readiness Checklist

- [ ] **Always compute all three watermarks ($N_{\text{mem}}, N_{\text{bw}}, N_{\text{comp}}$)** and size to the maximum;
- [ ] **Calculate $B_{\text{active}} = \text{QPS} \times \text{E2EL}$ via Little's Law** and isolate long-CoT (`>1,024` output tokens) into a separate Decode pool;
- [ ] **Apply `4.0×` output weight and `0.20×` cached-input weight** when sizing cloud PTUs;
- [ ] **Enforce dual-SLA `Goodput ≥ 99%`** (`TTFT ≤ SLA` AND `ITL ≤ SLA`) as the production acceptance gate.
