# Experiment #846: Enterprise MoE Dynamic Expert Load Balancing (`DeepSeek EPLB`) & `DeepEP` Straggler Sizer

Reproduces the quantitative metrics for Guide `#846` (`enterprise-moe-eplb-dynamic-expert-load-balancing-deepep-straggler-sizer-faq.md`):
- **Hierarchical `EPLB` Hot-Expert Replication (`1,000 QPS` `671B MoE`, `EP=32`)**: Compresses Zipfian hot-expert GPU token skew from `3.80×` to **`1.08×`** using just `2.4 GB/GPU` of extra HBM for `+1` redundant hot expert per GPU, eliminating synchronous `All-to-All Combine` straggler stalls (`6.8ms → 0.42ms/step`).
- **Latency & Fleet Impact**: Cuts `P99 ITL` from `21.4ms` to **`11.2ms` (`1.91×` faster)**, doubles GPU MFU (`44.2% → 88.6%`), and shrinks the serving fleet from `96× H200` (`$6.91M`) to **`40× H200` (`$2.88M`, saving `$4.03M / -58.3%` over 3 years)**.
