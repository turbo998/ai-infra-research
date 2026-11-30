# Enterprise Hybrid-Cloud Bursting & Prefix-Affinity AI Gateway Architecture Sizer (`#671`)

Reproducible analytical model evaluating **4 hybrid-cloud capacity & AI Gateway routing architectures** for `Llama-3.3-70B-Instruct` (`FP8`, `12K` input with `75%` shared prefix + `800` output tokens) under a `2.91×` diurnal traffic spike (`18 QPS` off-peak, `48 QPS` business hours, `135 QPS` campaign peak):

1. **Option A — 100% On-Premises Peak-Sized Static K8s Cluster (`96× H200`, Stateless Round-Robin)**: `18%` prefix hit rate, `34.3%` average 24h GPU utilization (`65.7%` idle waste), `$1,589,760/yr`.
2. **Option B — 100% Cloud Provisioned Throughput (`1,720 PTUs` Reserved for `135 QPS` Peak)**: `$3,096,000/yr` (`$2.03M/yr` off-peak idle PTU burn).
3. **Option C — Base `48× H200` (Round-Robin) + Reactive HTTP 429 / Timeout Spillover to PAYGO**: `2,180 ms` P99 TTFT (`+1,420 ms` reactive retry penalty), `28.4%` daily token volume spilled to expensive PAYGO, `$1,142,000/yr`.
4. **Option D — 3-Tier Hybrid (`32× H200` Prefix-Affinity Base + `300 PTU` Shoulder Cushion + Proactive Little's Law PAYGO Burst)**: Bounded-load consistent hashing raises local prefix hit rate from `18%` to **`78.5%`** (`1.75×` per-node QPS), cutting base fleet from `96` to **`32× H200`** (`82.6%` 24h utilization), limiting PAYGO burst to **`7.8%` of daily tokens**, achieving **`P99 TTFT = 490 ms`** (`Zero 429s`), and reducing annual TCO to **`$748,200/yr`** (saving **`52.9%` / `$841.6K/yr`** vs. On-Prem Peak and **`75.8%` / `$2.35M/yr`** vs. Cloud PTU Peak).

## Run

```bash
python experiments/enterprise_hybrid_cloud_bursting_prefix_affinity_gateway_sizer/run.py
pytest tests/test_enterprise_hybrid_cloud_bursting_prefix_affinity_gateway_sizer.py
```
