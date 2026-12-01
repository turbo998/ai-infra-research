# Experiment `#699`: Enterprise Teacher-Student SLM Distillation Flywheel (`671B/70B Teacher → 8B/14B Student`), `82/18` Confidence Cascade Router & `2.66-Day` Payback ROI Sizer

Reproducible analytical model evaluating the end-to-end ROI of distilling a `70B/671B` Teacher into a `14B-FP8` Student paired with an `82/18` confidence cascade at `400 QPS`.

## Run & Verify

```bash
python experiments/enterprise_teacher_student_slm_distillation_cascade_router_roi_sizer/run.py
python -m unittest tests/test_enterprise_teacher_student_slm_distillation_cascade_router_roi_sizer.py
```

## Key Quantitative Outputs (`results.json`)

- **Distillation Accuracy & Payback (`$11,420` CapEx Paid Back in `2.66 Days`)**: Lifts `14B` domain accuracy from `79.2%` (zero-shot) to **`93.4%`**, and **`94.6%` (`+0.8 pts` above 100% Teacher)** when combined with `18%` low-confidence escalation to the Teacher pool.
- **Fleet & 3-Year Savings (`400 QPS`)**: Cuts fleet from `96× H200` (`Scheme A`) to **`24× H200` (`8 Student + 16 Teacher`, `-75.0%` GPUs, `172.0 ms` weighted `P99 TTFT`, `7.9 ms` weighted `P99 TPOT`, saving `$4,686,148` over 3 years)**.
