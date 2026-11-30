# `#680 🏆` Milestone: Enterprise LLM Inference 5-Layer Compounding Acceleration Stack, Interference Matrix, Engine Selection (`SGLang` vs. `vLLM v1` vs. `TensorRT-LLM` vs. `NVIDIA Dynamo`) & TPM/PTU/GPU Fleet Sizer

Reproducible analytical model for **Playbook `#680` (Milestone)**.

## Quick Run

```bash
python experiments/enterprise_llm_inference_compounding_acceleration_stack_engine_sizer/run.py
pytest tests/test_enterprise_llm_inference_compounding_acceleration_stack_engine_sizer.py -q
```

## Key Verified Numbers (`300 QPS`, `16,384` Input / `1,024` Output Tokens)

- **TPM / TPS / Cloud PTU Conversion**: `294.91M Input TPM` + `18.43M Output TPM` = **`313.34M Unweighted TPM`** (`368.64M Weighted PTU TPM` at `4×` output weight $\rightarrow$ **`980 Cloud PTUs` at `$2,940,000/yr`**).
- **Compounding vs. Interference Law**: Naive multiplication of isolated layer speedups predicts an impossible `22.79×` gain; over-stacking conflicting optimizations (`Static γ=5 Draft × Wide-EP All-to-All + W4A16 INT4 Dequant`, **Arch C**) degrades `P99 TPOT` to **`27.6 ms`** (`61.5%` Goodput).
- **Golden 5-Layer Compounding Stack (Arch D)**: `NVIDIA Dynamo + Mooncake PD Disaggregation` + `L1-L3 400G RDMA KV Pool` (`88.5%` hit) + `Asymmetric P(TP=4)/D(TP=2)` + `Batch-Gated Native MTP (γ=2, Ω=2.24)` + `Native FP8` achieves **`P99 TTFT = 285 ms` (`6.46×` faster)**, **`P99 TPOT = 13.8 ms` (`72.5 tok/s/user`)**, and **`99.6%` SLA Goodput** on **`44× H200` (`12P + 32D`, `$732,336/yr`)**, saving **`116× H200` (`-72.5%`, `$1,930,704/yr`)** vs. Naive Co-located `vLLM` (**Arch B**, `160× H200`) and **`-75.1%` (`$2,207,664/yr`)** vs. Cloud PTUs (**Arch A**).
