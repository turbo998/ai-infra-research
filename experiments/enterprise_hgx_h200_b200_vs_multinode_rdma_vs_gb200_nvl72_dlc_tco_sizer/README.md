# Experiment #854: Enterprise Single-Node `8× HGX` vs. Multi-Node `RDMA` vs. Rack-Scale `GB200 NVL72` Supernode & DLC Sizer

Reproduces the quantitative metrics for Guide `#854` (`enterprise-hgx-h200-b200-vs-multinode-rdma-vs-gb200-nvl72-dlc-tco-sizer-faq.md`):
- **Rack-Scale `GB200 NVL72` Copper NVLink 5 Domain (`1.8 TB/s/GPU`, `34 μs` `All-to-All`) vs. Multi-Node `400G RDMA` (`480 μs` `All-to-All`) at `1,200 QPS` `671B MoE`**: Accelerates `EP=36/72` `All-to-All` **`14.12×`**, multiplies per-GPU throughput **`4.57×` (`1,850 → 8,450 tok/s`)**, and cuts `P99 ITL` to **`6.8ms`**.
- **Fleet & 3-Year TCO Impact**: Compresses `128× H200` (`$9.22M` 3-year TCO) down to **`36× GB200` (`$3.62M` including `>45kW` `PUE 1.11` Direct-to-Chip Liquid Cooling), saving `$5.60M` (`-60.7%`) over 3 years**.
