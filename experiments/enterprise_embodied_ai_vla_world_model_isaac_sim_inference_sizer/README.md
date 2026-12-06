# Experiment #831: Enterprise Embodied AI & VLA Robotics Sizer

Reproduces the quantitative metrics for Guide `#831` (`enterprise-embodied-ai-vla-world-model-isaac-sim-inference-sizer-faq.md`):
- **Dual-System `System-1` (`100 Hz`, `9.2ms` On-Board Flow-Matching) + `System-2` (`5 Hz` VLM Planner)**: Boosts control rate `18.2×` (`5.5 → 100.0 Hz`) and task success from `58.2%` to **`93.4%` (`+35.2 pts`)**.
- **`Isaac Lab + Cosmos` Synthetic Factory (`200` Robots)**: Cuts trajectory cost from `$48.00` to **`$0.04` (`-99.92%`)** and shrinks central GPUs from `96× H200` (`$6.91M`) to **`24× H200` (`$1.73M`)**, saving **`$5.18M`** in GPU TCO (`$9.98M` total program savings).
