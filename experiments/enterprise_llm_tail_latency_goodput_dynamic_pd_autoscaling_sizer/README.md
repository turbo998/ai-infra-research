# `#688` Enterprise LLM Tail-Latency (`P50 / P90 / P99`) Diagnosis, `SLA Goodput` Engineering & Elastic `xP:yD` PD Role-Flipping Autoscaling Sizer

Reproducible analytical model for **Playbook `#688`** evaluating:
1. **Kingman's Heavy-Tail Queueing Formula (`M/G/c`)**: Why enterprise prompt-length variance ($C_s^2 = 6.8$, spanning `256` to `32,768` tokens) inflates `P99 TTFT` to **`4,850 ms` (`17.02×` P50)** at `78%–85%` utilization.
2. **Colocated `Chunked Prefill` vs. `PD Disaggregation` Crossover Matrix**: Exact 3D decision boundary across prompt length $L_{\text{in}}$, coefficient of variation $C_s^2$, and `P99 TPOT` SLA.
3. **3-Lane Length-Bucketed Scheduling + `1.8s` Warm `Flex-PD` Role-Flipping (`14P + 6 Flex + 24D = 44× H200`)**: Slashes `P99 TTFT` **`13.47×` (`4,850 → 360 ms`)**, `P99 TPOT` **`4.36×` (`58.4 → 13.4 ms`)**, boosts `SLA Goodput` from **`51.8%` to `99.6%` (`+47.8 pts`)**, and cuts SLA-compliant fleet size from `92× H200` to **`44× H200` (`-52.2%`, saving `$3.03M` over 3 years)**.

## Run

```bash
python experiments/enterprise_llm_tail_latency_goodput_dynamic_pd_autoscaling_sizer/run.py
```
