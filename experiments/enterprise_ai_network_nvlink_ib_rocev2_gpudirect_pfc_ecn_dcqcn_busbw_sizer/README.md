# Experiment #839: Enterprise AI Fabric (NVLink vs InfiniBand vs RoCEv2/UEC), GPUDirect RDMA, PFC/ECN/DCQCN & algbw/busbw Sizer

Reproduces the quantitative metrics for Guide `#839` (`enterprise-ai-network-nvlink-ib-rocev2-gpudirect-pfc-ecn-dcqcn-busbw-sizer-faq.md`):
- **8-Rail Adaptive Packet Spraying + `ECN K_min=150 KB < PFC X_off=520 KB` + GPUDirect RDMA Zero-Copy (`512× H200` Cluster)**: Eliminates PCIe ACS CPU bounce-buffer bottlenecks (`11.5 → 46.8 GB/s` P2P) and static-ECMP elephant-flow collisions (`32.0% → 0.0%` PFC pause storms), lifting multi-node `nccl-tests` `busbw` from `26.5 GB/s` (`53.0%`) to **`46.6 GB/s` (`93.2%` line rate, `1.76×` speedup)**.
- **Network BOM & Stranded Compute Savings**: Cuts 512-GPU network BOM by **`-42.0%` (`$6.76M` InfiniBand NDR → `$3.92M` AI Ethernet RoCEv2, saving `$2.84M`)** while reclaiming **`96× H200` (`$6.91M`)** of network-stalled GPU compute.
