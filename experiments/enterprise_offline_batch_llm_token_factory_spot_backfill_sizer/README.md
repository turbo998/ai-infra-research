# Enterprise High-Throughput Offline/Batch LLM Token Factory & Spot GPU Backfill Sizer (`#674`)

Reproducible Python 3.12 stdlib quantitative model comparing 4 architectures for processing **100 Billion (`100B`) tokens/day** (`50M` documents/day, `L_in = 1,600` [800 shared template + 800 unique doc], `L_out = 400` tokens) on `Llama-3.3-70B-Instruct` within a strict **12-hour overnight SLA window (`20:00–08:00`)**:

1. **Option A (`cloud_managed_batch_api_50pct_off`)**: `$82,000/day` (`$29.93M/yr`, `$0.820/1M tokens`), `21.8h` P99 completion (`81.5%` 12h SLA compliance).
2. **Option B (`naive_fifo_ondemand_tp4_bf16`)**: Random arrival FIFO order yields `14.2%` prefix hit rate and `38.6%` length-variance bubble (`6,450 tok/s/GPU`), requiring **`360× H200 GPUs`** (`$16,416/day`, `$5.99M/yr`, `$0.1642/1M tokens`).
3. **Option C (`uncoordinated_spot_tp8_no_ckpt`)**: `TP=8` Spot H200 with `4h` monolithic shards suffers `28.4%` Spot preemption waste and `15.4h` P99 completion (`85.8%` 12h SLA compliance).
4. **Option D (`prefix_sorted_tp2_fp8_spot_backfill_recommended`)**: Two-stage offline scheduler (**Template Prefix Grouping `98.6%` hit** + **Length Bucketing `4.2%` bubble**) + **`TP=2 FP8` high-batch (`B=512`, `200 GB` KV pool) engine** achieving **`22,200 tok/s/GPU` (`3.44×` vs. Option B)** + **`32× H200` free night backfill from daytime online cluster** + **`76× Spot H200` with `60s` atomic Parquet micro-shard checkpointing (`0.8%` preemption waste)** — finishing `100B` tokens in **`11.4h`** at **`$1,190/day` (`$0.0119/1M tokens`, `-98.55%` vs. Cloud Batch API, `-92.75%` vs. Option B)**.

## Run

```bash
python experiments/enterprise_offline_batch_llm_token_factory_spot_backfill_sizer/run.py
pytest tests/test_enterprise_offline_batch_llm_token_factory_spot_backfill_sizer.py
```
