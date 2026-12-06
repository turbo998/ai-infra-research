# Experiment #827: Enterprise AIOps & Autonomous SRE Root-Cause Analysis Sizer

Reproduces the quantitative metrics for Guide `#827` (`enterprise-aiops-sre-incident-rca-drain3-causal-topology-agent-sizer-faq.md`):
- **Streaming `Drain3` Log-Template Mining + `eBPF` Causal Topology Walk**: Compresses per-incident telemetry from `1,200,000` to **`3,400` tokens (`-99.7%`)** and collapses `4,500` cascading alerts into **Top-3 upstream root-cause candidates**.
- **Accuracy, MTTR & Fleet (`800` Microservices)**: Lifts Top-3 RCA accuracy from `41.5%` to **`91.8%` (`+50.3 pts`)**, cuts MTTR from `42.0` to **`4.6` minutes (`-89.0%`)**, and shrinks AIOps GPUs from `64× H200` (`$4.61M`) to **`8× H200` (`$0.58M`)**, saving **`$4.03M`** in GPU TCO (plus `$8.40M` in avoided SLA downtime).
