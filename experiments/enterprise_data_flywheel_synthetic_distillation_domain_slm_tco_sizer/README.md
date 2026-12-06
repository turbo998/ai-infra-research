# Experiment #818: Enterprise Continuous Data Flywheel & Synthetic Distillation Sizer

Reproduces the quantitative metrics for Guide `#818` (`enterprise-data-flywheel-synthetic-distillation-domain-slm-tco-sizer-faq.md`):
- **`3.5%` Hard-Case Mining + Nighttime `R1` Execution-Verified Rejection Sampling**: `$0.012`/sample vs. `$18.50` human expert label (`-99.93%`).
- **`84%` Traffic Offloaded to Distilled `14B FP8` + `16%` on `671B` Teacher**: Domain accuracy increases from `93.2%` to **`94.6%` (`+1.4 pts`)**, decode ITL drops from `14.8ms` to **`3.8ms` (`3.89×` faster)**, and GPU fleet shrinks from `112× H200` (`$8.92M`) to **`28× H200` (`$2.80M`)**, saving **`$6.12M`** (`-75.0%`).
