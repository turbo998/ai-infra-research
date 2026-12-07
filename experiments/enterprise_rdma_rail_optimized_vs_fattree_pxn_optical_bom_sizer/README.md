# Experiment #847: Enterprise RDMA Topology (`Rail-Optimized + NCCL PXN` vs. `3-Tier Fat-Tree` vs. `2:1 Oversubscribed`) & Optical BOM Sizer

Reproduces the quantitative metrics for Guide `#847` (`enterprise-rdma-rail-optimized-vs-fattree-pxn-optical-bom-sizer-faq.md`):
- **8-Rail Optimized Leaf-Spine + `NCCL PXN` (`1,024× H200` Cluster)**: Keeps **`88.5%`** of collective and KV traffic within 1-hop Rail Leaf switches (`46.8 GB/s` / `93.6%` line-rate `busbw` vs. `24.8 GB/s` on a `2:1` oversubscribed cloud spine-leaf).
- **Switch & Optical BOM Savings**: Eliminates Core-tier switches and replaces `75%` of power-hungry `DSP` transceivers with `DAC / AEC / LPO`, cutting network BOM by **`-46.9%` (`$6.40M → $3.40M`, saving `$3.00M`)** while reclaiming **`112× H200` (`$8.06M`)** of oversubscription-stalled compute (**`$11.06M` total 3-year savings**).
