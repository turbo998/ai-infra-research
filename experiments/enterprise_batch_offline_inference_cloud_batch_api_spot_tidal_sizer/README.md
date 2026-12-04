# Experiment `#771`: Enterprise Batch & Offline High-Throughput Inference Sizer

Reproducible capacity & 3-year TCO model comparing **Cloud `50%-Off Batch API` (`$14.58M` 3-yr bill)**, **Self-Hosted Online Mode (`B=36` on `112× H200`)**, and **Template-Sorted RadixCache (`94.2%` Hit) + `B=384` Throughput Mode (`6,290 tok/s/H200`, `3.40×`) + `16× H200` Dedicated Base + `32× H200` Nighttime Tidal Borrow (`$1.26M` 3-yr TCO)** across `180B` tokens/day (`5.4T` tokens/month).

## Run

```bash
python experiments/enterprise_batch_offline_inference_cloud_batch_api_spot_tidal_sizer/run.py
```
