# Enterprise LLM Tail-Latency (`P50 / P90 / P99`) Diagnosis, `SLA Goodput` Engineering & `Dynamo / Mooncake` Sub-Second `PD` Role-Flipping Sizer (`#688`)

> **Language / 语言**: [简体中文](./enterprise-llm-tail-latency-goodput-dynamic-pd-autoscaling-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/tail-latency-goodput-pd-autoscaling-sizer-lab.html) · [🧮 Interactive HTML Sizer](../reports/enterprise-llm-tail-latency-goodput-dynamic-pd-autoscaling-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-llm-tail-latency-goodput-dynamic-pd-autoscaling-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_llm_tail_latency_goodput_dynamic_pd_autoscaling_sizer/run.py)

---

## 📌 3-Minute Executive Summary (For Cloud & AI Solution Architects)

One of the most frequent production failures in enterprise AI infrastructure occurs when a cluster sized for average (`P50`) latency passes synthetic fixed-length load tests with flying colors (`P50 TTFT = 285 ms`), only to suffer **`P99 TTFT = 4,850 ms` (`17.02×` P99/P50 amplification)** and **`P99 TPOT = 58.4 ms` (`4.23×` amplification)** under real enterprise traffic — collapsing **`SLA Goodput` to just `51.8%`**. Evaluated on a **`220 QPS` peak (`145 QPS` average) heavy-tail enterprise workload** (`Qwen2.5-72B / Llama-3.3-70B-FP8 TP=2` on `H200`, mean $L_{\text{in}}=4,096$, `P90` $=12,288$, `P99` $=32,768$ tokens, service-time squared coefficient of variation $C_s^2 = 6.8$, mean $L_{\text{out}}=512$, SLA: `P99 TTFT ≤ 500 ms` & `P99 TPOT ≤ 20 ms`), this playbook establishes the quantitative root-cause model and architectural cure:

1. **Kingman's Heavy-Tail Queueing Law (`M/G/c`): Why `P99` Explodes at `78%–85%` Utilization**:
   $$\mathbb{E}[W_q] \approx \left(\frac{\rho}{1 - \rho}\right) \cdot \left(\frac{C_a^2 + C_s^2}{2}\right) \cdot \frac{\mathbb{E}[S]}{c}$$
   - Unlike traditional web microservices ($C_s^2 \approx 0.2$), enterprise RAG/Agent prompts span `256` to `32,768` tokens (`128×` range), driving **$C_s^2 = 6.8$** (with bursty arrivals $C_a^2 = 2.4$).
   - At utilization $\rho = 0.85$, the queueing multiplier $\frac{\rho}{1-\rho}\cdot\frac{C_a^2+C_s^2}{2} = 5.67 \times 4.60 = \mathbf{26.1\times}$! A single `32K` prompt in a single FIFO queue triggers severe Head-of-Line (HoL) blocking across 16 subsequent `1K` interactive requests, adding **`+3,420 ms`** to `P99 TTFT`.
2. **Exact 3D Crossover Boundary Between Colocated `Chunked Prefill` and `PD Disaggregation`**:
   - **When Colocated `Chunked Prefill (chunk=2048)` Suffices**: Only when $L_{\text{in}} \le 2,048$, prompt variance is low ($C_s^2 \le 1.5$), `P99 TPOT` SLA is relaxed ($\ge 30\text{ ms}$), and fleet size is $< 8$ GPUs without RDMA.
   - **Where `PD Disaggregation` Becomes Mandatory**: Once **$L_{\text{in}} \ge 4,096$ (or $C_s^2 \ge 2.5$) with strict interactive SLA ($\text{P99 TPOT} \le 20\text{ ms}$)**, piggybacking a `2,048`-token prefill chunk onto a `B=64` Decode batch inflates that step's ITL from `12.8 ms` to **`58.4 ms` (`4.56×` periodic token freeze)**. Switching to `PD Disaggregation` cuts `P99 TTFT` by **`2.69×–13.47×`** and boosts `SLA Goodput` by **`+25.3 to +47.8 pts`**.
3. **3-Lane Length-Bucketed Scheduling + `Dynamo / Mooncake` `1.8s` Warm `Flex-PD` Role-Flipping (`44× H200`, `-52.2%` GPUs, Saving `$3.03M` over 3 Years)**:
   - **Eliminating HoL Blocking**: Partitioning requests at the AI Gateway into 3 length lanes (`Fast ≤2K`, `Medium 2K–16K`, `Heavy >16K`) slashes within-lane $C_s^2$ from `6.8` to **`0.65`**, cutting queueing wait by **`-97.2%` (`3,420 ms → 95 ms`)**.
   - **Eliminating Prefix-Miss Burst Starvation**: When a document upload batch drops Prefix Cache hit rate from `65%` to `20%`, effective Prefill FLOP demand spikes **`2.29×`** instantly while Kubernetes `HPA` takes **`180 s`** to cold-start and load `72 GB` weights. Deploying **`6× H200 Flex-PD` warm workers (`14P + 6 Flex-PD + 24D = 44× H200`)** flips Decode workers into Prefill workers in **`1.8 seconds`** without reloading weights, cutting burst `P99 TTFT` inflation from `1,180 ms` to **`48 ms` (`-95.9%`)**.
   - **Bottom-Line Impact**: Compared to brute-force over-provisioning a colocated fleet to **`92× H200`** (`$2.01M/yr`) just to keep utilization below `52%` for SLA compliance, **Scheme C (`44× H200`) cuts GPU count by `-52.2%`**, slashes `P99 TTFT` **`13.47×` (`4,850 → 360 ms`, `P99/P50 = 1.71×`)**, slashes `P99 TPOT` **`4.36×` (`58.4 → 13.4 ms`, `P99/P50 = 1.24×`)**, lifts `SLA Goodput` from `51.8%` to **`99.6%`**, and saves **`$3,027,264` over 3 years (`$0.203 / 1M Goodput Tokens`)**.

![Enterprise LLM Tail-Latency Diagnosis, SLA Goodput & Elastic PD Role-Flipping Architecture](../../assets/svg/enterprise-llm-tail-latency-goodput-dynamic-pd-autoscaling-sizer-faq-summary.svg)

---

## 🔍 Core Architecture Deep-Dive Q&A

### Q1: Why Does a Cluster That Passes Fixed-Length Load Tests at `80%` Utilization Suffer a `17×` `P99 TTFT` Explosion (`4,850 ms`) in Production?

Synthetic benchmarks with constant `4,096`-token prompts artificially set service-time variance $C_s^2 = 0$, hiding the **five production tail-latency pathologies**:

| Pathology ID & Root Mechanism | Unmitigated `P99` Penalty | Impacted SLA Metric | `#688` Architectural Remediation | Post-Fix Contribution | Reduction |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **`P1` Heavy-Tail Prompt HoL Blocking ($C_s^2=6.8$)**<br>One `32K` prompt blocks sixteen `1K` prompts in FIFO queue | **`+3,420.0 ms`** | `P99 TTFT`<br>(Queue Wait $W_q$) | **3-Lane Length-Bucketed Routing** (`≤2K` / `2K–16K` / `>16K`) + Chunked Preemption ($C_s^2: 6.8 \to 0.65$) | **`95.0 ms`** | **`-97.2%`** |
| **`P2` Colocated `Chunked Prefill` ITL Interference**<br>`2,048`-token prefill chunk piggybacked onto `B=64` Decode step | **`+45.6 ms / step`** | `P99 TPOT / ITL`<br>(`12.8 → 58.4 ms`) | **Strict Prefill-Decode (`PD`) Disaggregation** across dedicated H200 pools | **`0.6 ms`** | **`-98.7%`** |
| **`P3` Prefix-Cache Cold-Miss Burst (`h: 65% → 20%`)**<br>Effective Prefill FLOPs spike `2.29×` while K8s HPA takes `180s` | **`+1,180.0 ms`** | Burst `P99 TTFT` | **`Dynamo / Mooncake` `6× H200 Flex-PD` Warm Role-Flipping** (`1.8s` `D ↔ P` switch without weight reload) | **`48.0 ms`** | **`-95.9%`** |
| **`P4` Decode HBM Overflow (`>92%`) Sync Recompute**<br>Long outputs exhaust KV blocks, triggering synchronous preemption | **`+1,450.0 ms`** | `P99 E2EL` & Mid-Stream Freeze | **`82%` Soft KV Admission Watermark + `LMCache` PCIe Gen5 Host-DRAM Async Swap** | **`14.0 ms`** | **`-99.0%`** |
| **`P5` Python Gen-2 GC Pause (`42ms`) + RDMA Microburst**<br>Worker GC stop-the-world & unisolated KV RDMA vs. TP collectives | **`+64.0 ms`** | `P99 TPOT` Jitter | **`gc.freeze()` in Worker Loop + Idle Manual GC + Dual-DSCP (`TC6/TC3`) Layer-Wise Async** | **`1.2 ms`** | **`-98.1%`** |

---

### Q2: Where Is the Exact Quantitative Crossover Between Colocated `Chunked Prefill` and `PD Disaggregation`?

| Workload Profile & SLA Tier | Colocated `Chunked Prefill (2048)` `P99 TTFT / TPOT` | Colocated `SLA Goodput` | `PD Disaggregated` (`#688`) `P99 TTFT / TPOT` | `PD Disaggregated` `SLA Goodput` | Solution Architect Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Short Chat / Classification**<br>($L_{\text{in}} \le 1,536,\ C_s^2 \le 1.2$,<br>SLA: $\text{TPOT} \le 35\text{ ms}$) | `185.0 ms` / `18.4 ms` | **`98.8%`** | `170.0 ms` / `12.2 ms` | **`99.6%`** | ✅ **Colocated `Chunked Prefill` Sufficient**: Simpler operations, `<8` GPUs, no RDMA fabric required |
| **Medium Enterprise RAG (Crossover)**<br>($L_{\text{in}} = 4,096,\ C_s^2 = 2.8$,<br>SLA: $\text{TPOT} \le 20\text{ ms}$) | `780.0 ms` / `36.5 ms`<br>*(Violates TPOT by 1.83×)* | `74.2%` | **`290.0 ms` / `13.1 ms`** | **`99.5%`** | ⚖️ **Exact Crossover Boundary**: Switch to `PD Disaggregation` (`2.69×` faster `P99 TTFT`, `+25.3 pts` Goodput) |
| **Heavy-Tail Agentic / Long-Doc RAG**<br>(Mean $4\text{K}$, $\text{P99}=32\text{K},\ C_s^2 = 6.8$,<br>SLA: $\text{TTFT}\le 500\text{ms},\ \text{TPOT}\le 20\text{ms}$) | `4,850.0 ms` / `58.4 ms`<br>*(Severe SLA Collapse)* | `51.8%` | **`360.0 ms` / `13.4 ms`** | **`99.6%`** | 🚀 **Mandatory 3-Lane Length-Bucketed `PD` + Warm Role-Flipping**: `13.47×` faster `TTFT`, `4.36×` faster `TPOT`, `+47.8 pts` Goodput |

---

## 📊 Three-Scheme Capacity, `P50/P90/P99` Latency, `SLA Goodput` & 3-Year TCO Matrix

| Metric | Scheme A: Colocated `Chunked Prefill (2048)`<br>(`64× H200` Failing / `92× H200` Brute-Force SLA) | Scheme B: Static Fixed `PD Disaggregation`<br>(`18P + 38D = 56× H200`, Single FIFO + 180s HPA) | Scheme C (`#688` Target): 3-Lane `PD` + `1.8s` Flex-PD<br>(`14P + 6 Flex-PD + 24D = 44× H200` + `82%` KV Guard) |
| :--- | :---: | :---: | :---: |
| **Total Fleet Size (`H200 141GB`)** | `64× H200` *(Requires **`92× H200`** to meet SLA)* | `56× H200` (`18P + 38D`) | **`44× H200` (`14P + 6 Flex + 24D`, `-52.2%` vs. 92-GPU Colocated)** |
| **`TTFT` (`P50 / P90 / P99`)** | `285 ms` / `1,640 ms` / **`4,850 ms`** ❌ | `220 ms` / `610 ms` / **`1,420 ms`** ❌ | **`210 ms` / `295 ms` / `360 ms`** ✅ *(`13.47×` Faster)* |
| **`TTFT` Tail Amplification (`P99 / P50`)** | **`17.02×`** *(Severe HoL Blocking)* | `6.45×` *(Burst Prefill Starvation)* | **`1.71×`** *(Tight Tail Control)* |
| **`TPOT` (`P50 / P90 / P99`)** | `13.8 ms` / `34.2 ms` / **`58.4 ms`** ❌ | `11.2 ms` / `13.8 ms` / **`16.2 ms`** ✅ | **`10.8 ms` / `12.1 ms` / `13.4 ms`** ✅ *(`4.36×` Faster)* |
| **`TPOT` Tail Amplification (`P99 / P50`)** | **`4.23×`** *(Prefill Chunk Piggyback Stall)* | `1.45×` | **`1.24×`** *(Smooth Streaming)* |
| **Joint `SLA Goodput` (`%` & Effective QPS)** | **`51.8%`** (`114.0` Good QPS) | `81.5%` (`179.3` Good QPS) | **`99.6%` (`+47.8 pts`, `219.1` Good QPS)** |
| **Annual TCO (`USD / yr`)** | `$1,431,552` *(92-GPU SLA Fleet: **`$2,008,704/yr`**)* | `$1,260,672 / yr` | **`$999,616 / yr`** |
| **3-Year TCO & Net Savings** | `$4,294,656` *(92-GPU SLA Fleet: **`$6,026,112`**)* | `$3,782,016` | **`$2,998,848` (Saves `$3,027,264` vs. 92-GPU Colocated)** |
| **Cost per `1M` Goodput Tokens** | `$0.564 / 1M Goodput Tokens` | `$0.312 / 1M Goodput Tokens` | **`$0.203 / 1M Goodput Tokens` (`-64.0%`)** |

---

## ✅ Pre-Production Architect Checklist

- [ ] **Ban Fixed-Length Synthetic Load Tests**: Inject realistic log-normal/bimodal prompt distributions (`P90 = 12K`, `P99 = 32K`, $C_s^2 \ge 5.0$) and gate sign-off on **`SLA Goodput ≥ 99%`** (percentage of requests meeting BOTH `TTFT` and `TPOT` SLAs simultaneously).
- [ ] **Enforce 3-Lane Length-Bucketed Routing at the AI Gateway**: Route `≤2K`, `2K–16K`, and `>16K` prompts into isolated sub-queues (`Envoy AI Gateway / Higress / Dynamo Router`) so `32K` document ingestion never blocks interactive chat.
- [ ] **Configure `10%–15%` `Flex-PD` Warm Role-Flipping Workers**: Use `Dynamo / Mooncake` warm role-switching (`1.8s` KV drain without reloading `72 GB` weights) triggered when Prefill queue depth $Q_P > 12$ or Prefix hit rate drops below `40%`.
- [ ] **Cap Decode HBM Admission at `82%` + Freeze Python GC**: Trigger async Host-DRAM KV offloading (`LMCache`) above `82%` HBM occupancy and call `gc.freeze()` after worker initialization to eliminate `42 ms` Gen-2 GC stalls.
