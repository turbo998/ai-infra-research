# Enterprise MoE Dynamic Expert Load Balancing (`DeepSeek EPLB`), Redundant Hot-Expert Replication & `DeepEP` Straggler Sizer (#846)

> **Executive Summary (3-Minute Read)**: Serving **`1,000 QPS` on a large sparse MoE model (`DeepSeek-V3/R1 671B` with `256` routed experts, `Top-8` active per token across `EP=32` GPUs)** using **static 1:1 uniform expert placement (`8` experts/GPU, zero redundant replicas)** triggers severe straggler bottlenecks under real enterprise domain traffic (e.g., bursts of Python/SQL coding or legal contract analysis): the top `12.5%` domain-hot experts receive **`3.80×` the mean token load**, causing the 4 GPUs hosting them to stall the other 28 GPUs at every synchronous `All-to-All Combine` barrier (`+6.8ms/token` stall, pushing `P99 ITL` to `21.4ms`, dropping GPU MFU to `44.2%`, and requiring **`96× H200` GPUs = `$6.91M` 3-year TCO**). By enabling **Hierarchical `EPLB` (Expert Parallelism Load Balancing) with Redundant Hot-Expert Replication**—allocating just **`+1` redundant expert slot per GPU (`9` physical slots/GPU = `288` total slots for `256` logical experts, costing only `+2.4 GB` HBM/GPU or `1.7%` of H200 memory)** combined with **Node-First Group Packing and 10-minute sliding-window zero-downtime weight swaps**—enterprises flatten max-to-mean GPU token skew from `3.80×` to **`1.08×`**, cut straggler wait by **`-93.8%` (`6.8 → 0.42ms`)**, accelerate `P99 ITL` **`1.91×` (`21.4 → 11.2ms`)**, double GPU MFU to **`88.6%`**, and shrink the fleet from `96× H200` to **`40× H200` (`-58.3%`, saving `$4.03M` over 3 years)**.

![Enterprise MoE Dynamic Expert Load Balancing EPLB & DeepEP Straggler Sizer](../../assets/svg/enterprise-moe-eplb-dynamic-expert-load-balancing-deepep-straggler-sizer-faq-summary.svg)

---

## 1. Executive Summary Card: Static EP vs. Hierarchical `EPLB` Matrix

| Dimension | ⛔ Static 1:1 Uniform EP (`8` Experts/GPU) | ⚠️ Topology-Blind Hot Replication | ✅ Hierarchical `EPLB` (`8 Base + 1 Hot/GPU`) | Architectural Gain & Principle |
| :--- | :--- | :--- | :--- | :--- |
| **Physical Slots per GPU (`EP=32`)** | `8` slots (`256` total, `0` redundant) | `9` slots (`288` total, random cross-node) | **`9` slots (`256` base + `32` hot copies, `+2.4 GB` HBM)** | Uses only `+1.7%` of `141GB H200` HBM |
| **Max-to-Mean GPU Token Skew** | **`3.80×`** (4 hot GPUs bottleneck all 32) | `1.42×` | **`1.08×` (near-ideal `1.00×` uniform balance)** | Eliminates Zipfian domain skew |
| **Per-Token Straggler Barrier Wait** | `+6.80 ms/tok` | `+1.85 ms/tok` | **`+0.42 ms/tok` (`-93.8%` barrier stall)** | Saves `6.38ms` per decode step |
| **Streaming Tail (`P99 ITL`) & MFU** | `21.4 ms` · `44.2%` MFU | `14.5 ms` · `68.5%` MFU | **`11.2 ms` (`1.91×` faster) · `88.6%` MFU** | Strictly meets `<14.5ms` streaming SLA |
| **Fleet & 3-Year TCO (`1,000 QPS`)** | **`96× H200` (`$6.91M`)** | `56× H200` (`$4.03M`) | **`40× H200` (`$2.88M`, `-$4.03M / -58.3%` saved)** | `+2.4GB/GPU` saves `56× H200` GPUs! |

---

## 2. Companion Interactive Tools & Reproducible Model

- 📱 **461st Interactive H5 Learning Lab**: [`docs/h5/moe-eplb-expert-load-balancing-deepep-straggler-lab.html`](../h5/moe-eplb-expert-load-balancing-deepep-straggler-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-moe-eplb-dynamic-expert-load-balancing-deepep-straggler-sizer.html`](../reports/enterprise-moe-eplb-dynamic-expert-load-balancing-deepep-straggler-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-moe-eplb-dynamic-expert-load-balancing-deepep-straggler-sizer-cards.html`](../reports/enterprise-moe-eplb-dynamic-expert-load-balancing-deepep-straggler-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_moe_eplb_dynamic_expert_load_balancing_deepep_straggler_sizer/run.py`](../../experiments/enterprise_moe_eplb_dynamic_expert_load_balancing_deepep_straggler_sizer/run.py)
