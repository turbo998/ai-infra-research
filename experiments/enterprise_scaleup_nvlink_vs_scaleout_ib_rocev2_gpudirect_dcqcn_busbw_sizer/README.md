# `#742` Enterprise Scale-Up NVLink vs. Scale-Out IB/RoCEv2, GPUDirect RDMA & DCQCN BusBW Sizer

Reproducible analytical model for a `512× H200` (`64` nodes × `8× 400G`) AI cluster comparing Unoptimized RoCEv2 (`16.2 GB/s` All-to-All), Tuned Flowlet RoCEv2 (`39.8 GB/s`), InfiniBand NDR 400G (`46.2 GB/s`), and `1:1 Rail-Optimized AI Ethernet RoCEv2` with Packet Spraying, `ECN (160KB) << PFC (2,400KB)`, and Dual-DSCP QoS (`45.1 GB/s` All-to-All, `47.6 GB/s` P2P `busbw`, `-44.2%` fabric CapEx vs. IB).
