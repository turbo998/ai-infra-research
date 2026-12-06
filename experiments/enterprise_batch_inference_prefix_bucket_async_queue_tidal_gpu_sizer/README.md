# Experiment #822: Enterprise Batch Inference, Prefix-Tree Sorting & Tidal GPU Sizer

Reproduces the quantitative metrics for Guide `#822` (`enterprise-batch-inference-prefix-bucket-async-queue-tidal-gpu-sizer-faq.md`):
- **Global Radix Prefix-Tree Sorting (`94.2%` KV hit) + 2D Length Bucketing (`<3.5%` straggler waste)**: Boosts per-H200 effective throughput **`3.85×` (`1,420 → 5,467 tok/s`)**.
- **Nighttime Tidal Offloading (`68%` volume on `$0` off-peak online GPUs)**: Shrinks dedicated batch fleet from `96× H200` (`$6.91M`) to **`16× H200` (`$1.15M`)**, cuts unit cost to **`$0.0068 / 1M` tokens (`-84.3%`)**, and saves **`$5.76M`** (`-83.3%`).
