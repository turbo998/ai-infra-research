# Enterprise `128K–1M` Ultra-Long-Context Inference Parallelism Sizer (`#669`)

Reproducible analytical model comparing single-node `TP=8`, pure `DeepSpeed-Ulysses (SP=32)`, naive contiguous `Ring Attention (CP=32)`, and **2D Hybrid `USP (Intra-Node NVLink Ulysses=8 × Inter-Node 400G RDMA ZigZag-Ring=4)` + `FP8 KV PD Disaggregation`** on `Llama-3.1-70B-Instruct` at `128K–1M` context lengths.

## Run

```bash
python experiments/enterprise_ultra_long_context_128k_1m_usp_ulysses_ring_attention_sizer/run.py
pytest tests/test_enterprise_ultra_long_context_128k_1m_usp_ulysses_ring_attention_sizer.py
```
