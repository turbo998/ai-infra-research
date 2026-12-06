# Experiment #828: Enterprise Hybrid Edge-Cloud AI Split-Routing Sizer

Reproduces the quantitative metrics for Guide `#828` (`enterprise-hybrid-edge-cloud-onprem-appliance-burst-routing-sizer-faq.md`):
- **`78/22` Hybrid Edge-Cloud Split-Routing (`50` Sites, `800` QPS)**: `2U` air-cooled site appliances serve `78%` real-time/PHI traffic locally at **`14.5ms` P99 latency** (`12.8×` faster than `185ms` WAN) with **`99.995%` offline survivability**.
- **WAN & Fleet Savings**: Cuts WAN backhaul by **`-86.0%`** (`12.0 → 1.68 Gbps`), shrinks central cloud GPUs from `88× H200` to **`20× H200` (`-77.3%`)**, and cuts 3-year total TCO from `$8.50M` to **`$4.32M` (saving `-$4.18M` vs. Cloud-Only and `-$6.88M` vs. Pure On-Prem)**.
