# Experiment `#786`: Enterprise Speculative Decoding (`DeepSeek MTP` vs. `EAGLE-3` vs. `Draft-Target`) Batch Break-Even Sizer

Reproducible Roofline arithmetic-intensity break-even ($B_{\text{crit}} = 36$) and 3-year TCO model at `400 QPS` (`P99 ITL ≤ 8.0ms` SLA) comparing **Standard Decoding Capped at `B=12` (`64× H200`, `$5.04M`)**, **Standalone Draft-Target (`48× H200`, `$3.78M`)**, and **Dynamic Batch-Gated `DeepSeek MTP / EAGLE-3` (`2.48` tok/step, `2.21×` speedup at `B=20`, `6.2ms` ITL, `32× H200`, `$2.52M`)**.

## Run

```bash
python experiments/enterprise_speculative_decoding_mtp_eagle3_draft_batch_breakeven_sizer/run.py
```
