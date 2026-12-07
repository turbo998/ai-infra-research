# Experiment #838: Enterprise Parallelism (TP/PP/DP/EP) & Inference Acceleration Sizer for Dense & MoE

Reproduces the quantitative metrics for Guide `#838` (`enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-sizer-faq.md`):
- **Decoupled `Attention-DP × Expert-EP (DeepEP)` vs. Naive Cross-Node `TP=16` on `671B MoE` (`800 QPS`)**: Eliminates `2L = 122` synchronous cross-node All-Reduce stalls per token (`18.6ms` communication tax), lifting per-GPU throughput **`3.11×` (`1,480 → 4,610 tok/s/H200`)** and cutting `P99 TPOT` from `34.2ms` to **`11.8ms` (`6.4ms` at low batch with `MTP/EAGLE-3`)**.
- **Adaptive Speculative Decoding (`B_crit = 36`) + `Block-Scaled FP8` + `86%` Prefix Caching**: Shrinks the serving fleet from `112× H200` (`$8.06M`) to **`36× H200` (`$2.59M`, saving `$5.47M / -67.9%` over 3 years)**.
