# Milestone `#685 🏆`: Enterprise Multi-Workload AI Platform Capacity Master Blueprint (`QPS ↔ TPM ↔ TPS ↔ PTU ↔ GPU` Unified Sizer & 3-Year TCO Crossover)

Reproducible analytical model for **Milestone `#685`**:
- **5 Canonical Enterprise Workload Scenarios (`370 QPS` Daytime Peak + `30B Tokens/Night` Batch)**:
  1. `S1` Real-Time Full-Duplex Voice Agent (`45 QPS`, $L_{\text{in}}=1,536, L_{\text{out}}=96$, `P99 TTFT ≤ 180 ms`, `P99 TPOT ≤ 12 ms`)
  2. `S2` IDE Code Completion & Inline Repo Edit (`180 QPS`, $L_{\text{in}}=8,192, L_{\text{out}}=64$, `P99 TTFT ≤ 220 ms`, `P99 TPOT ≤ 8.5 ms`)
  3. `S3` Enterprise Knowledge RAG & Multi-Turn Copilot (`120 QPS`, $L_{\text{in}}=12,288, L_{\text{out}}=512$, `P99 TTFT ≤ 650 ms`, `P99 TPOT ≤ 18 ms`)
  4. `S4` Agentic Hybrid `<think>` Deep Reasoning (`25 QPS`, $L_{\text{in}}=8,192, L_{\text{out}}=3,584$, `P99 TTFT ≤ 1,200 ms`, `P99 TPOT ≤ 16 ms`)
  5. `S5` Nightly `30B-Token` Document Extraction & Eval Factory (`130.2 QPS` over `8h`, harvested on `40` daytime GPUs in `6.4 hours` with `0` extra CapEx GPUs)
- **Three-Watermark + Little's Law + M/G/c Queueing Fleet Sizer**: Consolidates `128× H200` (Siloed Scheme A) / `80× H200` (Monolithic Colocated Scheme B) down to **`48× H200` (`16P + 12 Fast-D + 20 High-Batch-D`, `-62.5%` GPUs)** at **`99.6%` SLA Goodput** and **`$1,082,400/yr` (`$0.058 / 1M Weighted Tokens`)**.

## Run
```bash
python experiments/enterprise_milestone_685_tpm_tps_ptu_gpu_5scenario_sla_tco_crossover_sizer/run.py
```
