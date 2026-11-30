# `#676` Enterprise 500-Tenant Multi-LoRA Serving vs. Dedicated Merged Pods Sizer (`S-LoRA / Punica / vLLM`)

Reproducible analytical model for **Playbook `#676`**, evaluating 4 enterprise multi-tenant serving architectures for `500` domain/tenant LoRA adapters (`r=64` across all `7` linear projections on `Llama-3.3-70B-FP8`, `240 QPS` aggregate traffic, `L_in=2,048`, `L_out=384`, Zipf $\alpha=1.15$).

## Key Quantitative Outputs
- **LoRA Adapter Footprint (`r=64`, `80` layers, `7` projections)**: **`830.47M` parameters** = **`1.661 GB` (`BF16`)** / **`0.830 GB` (`FP8`)** = **`0.415 GB/GPU` (`TP=2 FP8`)**. All `500` adapters occupy **`415.0 GB`** in Host Pinned DDR5 RAM.
- **Architecture A (Dedicated Merged-Weight Pods, Top-64 Tenants Only)**: **`128× H200` (`$2,129,920/yr`)**, `82.4%` Goodput (drops `436` long-tail tenants); serving all `500` tenants dedicatedly requires `1,000× H200` (`$16.64M/yr`).
- **Architecture B (Naive Uncached On-Demand Disk/NFS LoRA Swapping, `16× H200`)**: `42.5%` L1 hit rate, `662.0 ms` swap stall, **`1,840 ms` P99 TTFT**, **`58.4 ms` P99 TPOT**, `41.8%` Goodput.
- **Architecture C (Stateless Round-Robin Multi-LoRA without Tenant Affinity, `20× H200`)**: `68.2%` L1 hit rate, `14.2` active adapters/batch, **`38.2 ms` P99 TPOT (`+66.1%` overhead)**, `78.5%` Goodput.
- **Architecture D (Recommended Tenant-Affinity Gateway + 3-Tier `S-LoRA` Paged Pool, `16× H200`)**: **`96.8%` HBM L1 Hit Rate** (`40` slots/replica = `16.6 GB/GPU`), **`3.4` active adapters/batch (`+7.8%` TPOT overhead -> `24.8 ms`)**, async PCIe Gen5 prefetch (`56 GB/s`, `1.2 ms` effective stall -> **`285 ms` P99 TTFT**), **`99.4%` Goodput**, and **`$266,304/yr` (`-87.5%` GPUs vs. Top-64 Dedicated, `-98.4%` vs. 500 Dedicated)**.

## Run & Verify
```bash
python experiments/enterprise_multi_lora_adapter_serving_pool_sizer/run.py
pytest tests/test_enterprise_multi_lora_adapter_serving_pool_sizer.py
```
