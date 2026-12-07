# Enterprise Single-Node `8-GPU HGX (H200/B200)` vs. Multi-Node `RDMA` vs. Rack-Scale `GB200/GB300 NVL72` Supernode & `>45kW DLC` Sizer (#854)

> **Executive Summary (3-Minute Read)**: Scaling **`1,200 QPS` of `DeepSeek-V3/R1 671B` or `1T+` Sparse MoE inference** across **16 standard 8-GPU `HGX H200` nodes (`128× H200`, `$9.22M` 3-year TCO)** hits the **8-GPU Scale-Up Cliff**: once Expert Parallelism (`EP=32/64`) crosses the 8-GPU chassis boundary, interconnect bandwidth drops `18×` from `900 GB/s` intra-node NVLink to `50 GB/s` `400G RDMA` NICs, stretching per-layer `All-to-All` latency to `480 μs` and capping throughput at `1,850 tok/s/GPU`. In data centers equipped with **`>45 kW/rack` Direct-to-Chip Cold-Plate Liquid Cooling (`DLC`, `PUE 1.11`)**, deploying **Rack-Scale Copper Supernodes (`NVIDIA GB200 / GB300 NVL72` with `72` GPUs in a unified `1.8 TB/s/GPU` = `130 TB/s` passive copper NVLink 5 domain + `17 TB` Grace LPDDR5X C2C memory)** keeps `EP=36/72` `All-to-All` entirely inside the copper backplane (`34 μs/layer`, **`14.12×` faster**), lifts per-GPU throughput **`4.57×` (`1,850 → 8,450 tok/s`)**, cuts `P99 ITL` to **`6.8 ms`**, and compresses the fleet from `128× H200` to **`36× GB200` (`$3.62M` 3-year TCO, saving `$5.60M / -60.7%`)**.

![Enterprise Single-Node HGX vs Multi-Node RDMA vs GB200 NVL72 & DLC Sizer](../../assets/svg/enterprise-hgx-h200-b200-vs-multinode-rdma-vs-gb200-nvl72-dlc-tco-sizer-faq-summary.svg)

---

## 1. Executive Summary Card: 3-Form-Factor Hardware & Cooling Matrix (`1,200 QPS` `671B MoE`)

| Dimension | 📘 Single-Node `8× H200 / B200 HGX` | ⛔ Multi-Node `16×8 H200` Over `400G RDMA` | ✅ Rack-Scale `GB200 NVL72` Clique (`36× GB200`) | Architectural Boundary & Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **NVLink Scale-Up Domain** | `8 GPUs` (`1.13 TB` H200 / `1.54 TB` B200) | `8 GPUs/node` (Cross-node drops to `50 GB/s`) | **`72 GPUs` (`1.8 TB/s/GPU` copper backplane + `17 TB` C2C)** | Eliminates cross-node RDMA bottleneck for `EP≤72` |
| **MoE `All-to-All` Latency / Layer** | Intra-node only (small batch) | `480 μs / layer` | **`34 μs / layer` (`14.12×` faster)** | Passive 0W copper backplane inside rack |
| **Rack Power & Cooling Regime** | `10.5–14.5 kW/node` (Air / RDHx `≤45 kW`) | `25–42 kW/rack` (`PUE 1.35–1.48`) | **`132 kW/rack` (Mandatory Cold-Plate `DLC`, `PUE 1.11`)** | **Switch to Cold-Plate DLC above `45 kW/rack`** |
| **Throughput & Streaming `P99 ITL`** | `3,800 tok/s/GPU` | `1,850 tok/s/GPU` · `13.8 ms` ITL | **`8,450 tok/s/GPU` (`4.57×`) · `6.8 ms` ITL** | Partition into `2×36` independent `IMEX` fault domains |
| **Fleet & 3-Year TCO (`1,200 QPS`)** | Multiple 8-GPU silos (`$4.90M`) | **`128× H200` (`$9.22M`)** | **`36× GB200` (`$3.62M`, `-$5.60M / -60.7%` saved)** | Saves `92` GPUs & `-$5.60M` |

---

## 2. Companion Interactive Tools & Reproducible Model

- 📱 **469th Interactive H5 Learning Lab**: [`docs/h5/hgx-h200-b200-vs-multinode-rdma-vs-nvl72-dlc-lab.html`](../h5/hgx-h200-b200-vs-multinode-rdma-vs-nvl72-dlc-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-hgx-h200-b200-vs-multinode-rdma-vs-gb200-nvl72-dlc-tco-sizer.html`](../reports/enterprise-hgx-h200-b200-vs-multinode-rdma-vs-gb200-nvl72-dlc-tco-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-hgx-h200-b200-vs-multinode-rdma-vs-gb200-nvl72-dlc-tco-sizer-cards.html`](../reports/enterprise-hgx-h200-b200-vs-multinode-rdma-vs-gb200-nvl72-dlc-tco-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_hgx_h200_b200_vs_multinode_rdma_vs_gb200_nvl72_dlc_tco_sizer/run.py`](../../experiments/enterprise_hgx_h200_b200_vs_multinode_rdma_vs_gb200_nvl72_dlc_tco_sizer/run.py)
