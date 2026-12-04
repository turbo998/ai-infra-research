# 企业大模型选型与并行切分算卡指南：稠密模型（`Dense 70B / 405B`）vs. 稀疏专家模型（`MoE 235B-A22B / 671B-A37B`）三道水位线差异、`TP/PP/DP/EP` 通信代价与七大推理加速组合（`#746`）

> **Language / 语言**: **简体中文** | [English](./enterprise-dense-70b-405b-vs-moe-235b-671b-parallelism-three-watermark-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/dense-70b-405b-vs-moe-235b-671b-parallelism-sizer-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-dense-70b-405b-vs-moe-235b-671b-parallelism-three-watermark-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-dense-70b-405b-vs-moe-235b-671b-parallelism-three-watermark-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_dense_70b_405b_vs_moe_235b_671b_parallelism_sizer/run.py)

![Enterprise Dense 70B/405B vs Sparse MoE 235B/671B Parallelism & 3-Watermark Sizer Summary](../../assets/svg/enterprise-dense-70b-405b-vs-moe-235b-671b-parallelism-three-watermark-sizer-faq-summary.svg)

---

## 📌 一、3 分钟核心结论卡片（Executive Summary for Cloud & AI Solution Architects）

当企业规划私有化大模型底座（峰值 `200 QPS`，平均输入 $L_{\text{in}} = 16,384$ Tokens，共享前缀命中率 `70%` 即增量计算 `4,915` Tokens，平均输出 $L_{\text{out}} = 512$ Tokens，SLA：$\text{P99 TTFT} \le 350\text{ ms}$ 且 $\text{P99 TPOT} \le 15.0\text{ ms}$）时，架构师最核心的选型决策是：**该选 `Llama-3.3-70B (Dense)`、`Qwen3-235B-A22B (中型 MoE)`、`Llama-3.1-405B (巨型 Dense)` 还是 `DeepSeek-V3/R1 671B-A37B (旗舰 MoE)`？为什么 `235B/671B MoE` 的总参数量比 `70B/405B` 大得多，推理解码速度却反而快 `1.3×–3.8×`？**

1. **物理本质：MoE 解耦了“第一道显存容量水位（按总参数 $M_{\text{total}}$）”与“第二/三道带宽算力水位（按单词激活参数 $M_{\text{active}}$）”**：
   - **稠密模型（Dense `70B / 405B`）是 100% 全激活**：`405B FP8` 每生成 `1` 个 Token，都必须把 **`412 GB` 全部权重**从 HBM 读入寄存器并执行 $2 \times 405\text{B} = 810\text{ GFLOPs}$ 运算；哪怕占满整台 8 卡 `H200`（`TP=8`），高并发下仍被 HBM 带宽与 `126 层 × 2 = 252 次 AllReduce/tok` 锁死，承载 `200 QPS` 需 **`96× H200`（`12` 台 8 卡服务器，3 年 TCO 高达 `$626.3万`）**。
   - **中型稀疏 MoE（`Qwen3-235B-A22B`：总参数 `235B`，每词仅激活 `22B` = `9.4%`）是“单机 8 卡无 RDMA 场景的性价比之王”**：`FP8` 总权重 `240 GB` 仅需 `4` 张或 `8` 张 `H200` 即可单机装下（免跨机 RDMA），而每生成 `1` 个 Token 的计算量仅相当于 **`22B` 小模型（比 `70B Dense` 少算 `68.6%`！）**，在相同 **`24× H200`（`3` 台服务器，3 年 `$156.6万`）** 下不仅模型能力跃升一档，且 **`P99 TTFT` 压至 `210 ms`、`P99 TPOT` 压至 `9.2 ms`（比 70B Dense 还快 `22%`）**！
   - **旗舰稀疏 MoE（`DeepSeek-V3/R1 671B-A37B`：总参数 `671B`，每词仅激活 `37B` = `5.5%` + `MLA` 潜向量压缩 KV）是“多机 RDMA 集群的终极旗舰”**：单词算力仅为 `405B Dense` 的 **`1 / 10.9`**，且 `MLA FP8`（`34.31 KiB/tok`）将 KV 显存与跨机 PD 传输量比 `405B GQA-8`（`252 KiB/tok`）砍掉 **`-86.4%`**；采用 **非对称 `PD 分离`（Prefill `TP=4×DP` + Decode `Attention DP × Wide-EP=24/32` + `DeepEP IBGDA` + 原生 `MTP`）**，仅需 **`36× H200`** 即可稳抗 `200 QPS`（`P99 TTFT = 295 ms`、`P99 TPOT = 13.8 ms`），**比 `405B Dense` 省卡 `-62.5%`（`96 → 36` 卡），3 年净省 `$391.5万`！**

```mermaid
flowchart TB
    Start["企业 200 QPS @ 16K 生产负载选型\n(SLA: P99 TTFT <= 350ms · P99 TPOT <= 15ms)"] --> Q1{"是否具备多机 400G RDMA\n且需最强代码/数学/长文推理？"}
    Q1 -->|"是 (多机 400G RoCEv2/IB)"| DS["首选旗舰 MoE: DeepSeek-V3/R1 671B-A37B\n• 切分: P池 TP=4×DP · D池 Attn-DP×Wide-EP + DeepEP + MTP\n• KV: MLA FP8 (34.3 KiB/tok, 比 GQA 省 78.6%)\n• 定容: 36× H200 (比 405B Dense 96卡省 62.5% · 3年省 $391.5万)"]
    Q1 -->|"否 (仅单机 8卡 HGX 或预算受限)"| Q2{"单机 8×H200 (1,128GB HBM)\n追求最高智商还是极简兼容？"}
    Q2 -->|"最高智商 + 极速 TPOT"| Qwen["首选中型 MoE: Qwen3-235B-A22B FP8\n• 切分: 机内 TP=4 × EP=8 (零跨机通信) + EAGLE-3/MTP\n• 激活仅 22B (比 70B 少算 68.6%)\n• 定容: 24× H200 (P99 TPOT 9.2ms · 3年 $156.6万)"]
    Q2 -->|"100% 稠密生态兼容"| Llama70["选标准稠密: Llama-3.3-70B FP8\n• 切分: 机内 TP=2 × DP=4 + Prefix Cache + EAGLE-3\n• 定容: 24× H200 (P99 TPOT 11.8ms · 3年 $156.6万)"]
```

---

## 🔍 二、架构师灵魂拷问 Q&A（机理拆解与白板手算公式）

### Q1：为什么稀疏 MoE 模型在算“三道 GPU 水位线”时，绝对不能套用稠密模型的公式？精确手算公式是什么？

在稠密模型（Dense）中，总参数量 $P_{\text{total}}$ 等于每 Token 激活参数量 $P_{\text{active}}$；而在稀疏 MoE 模型（共 $E_{\text{total}}$ 个路由专家，每 Token 选 Top-$k$ 个专家）中，二者相差 `3~18 倍`：

1. **第一道水位线（显存容量水位 $N_{\text{mem}}$ — 按总权重 $M_{\text{total}}$ 计算）**：
   无论单次请求激活几个专家，**全部路由专家权重都必须常驻 HBM 显存**（否则从 PCIe DDR5 动态加载专家会慢 `75 倍`）：
   $$M_{\text{weights}} = P_{\text{total}} \times b_{\text{bytes}} \quad (\text{例如 } 671\text{B FP8} \approx 671\text{ GB},\ 235\text{B FP8} \approx 240\text{ GB})$$
2. **第二道水位线（Decode HBM 带宽水位 $N_{\text{bw}}$ — 按当前批次并集激活专家数 $E_{\text{union}}(B)$ 计算！）**：
   - 当单流并发 **`B = 1`** 时，每生成一个 Token 只需从 HBM 读取共享层 + 被选中的 $k$ 个专家（即 **`M_{\text{active}}`**，`235B-A22B` 仅读 **`24 GB`**，`671B-A37B` 仅读 **`38 GB`**，而 `405B Dense` 必须读 **`412 GB`**！）。
   - 当实例内并发批次增大为 $B$ 时，根据概率并集公式，每层期望被至少一个 Token 命中的专家比例为：
     $$f_{\text{active}}(B) = 1 - \left(1 - \frac{k}{E_{\text{total}}}\right)^{B_{\text{local}}}$$
   - **这就是为什么大规模 MoE 在 Decode 阶段严禁跑 `TP=16`（所有卡共享同一个大 $B$，导致每张卡都要读 `86.5%` 的专家切片），而必须跑 `Attention DP × Wide-EP`（将专家分散到 `16~32` 张卡上，每张卡只负责本卡驻留的 `8~16` 个专家，单步 HBM 读取量骤降 `4.5 倍`）！**
3. **第三道水位线（Prefill 算力水位 $N_{\text{compute}}$ — 严格按激活参数 $P_{\text{active}}$ 计算！）**：
   无论 Batch 多大，每个输入 Token 在 MoE 层永远只与它命中的 $k$ 个专家做矩阵乘：
   $$\text{FLOPs}_{\text{prefill}}(L_{\text{delta}}) \approx 2 \times P_{\text{active}} \times L_{\text{delta}}$$
   - 处理同样的 `4,915` 个增量输入词：
     - `405B Dense`：$2 \times 405\text{B} \times 4,915 = \mathbf{3,981\text{ TFLOPs / req}}$；
     - `671B-A37B MoE`：$2 \times 37\text{B} \times 4,915 = \mathbf{363.7\text{ TFLOPs / req}}$（**算力消耗仅为 `405B Dense` 的 `1 / 10.9`！**）；
     - `235B-A22B MoE`：$2 \times 22\text{B} \times 4,915 = \mathbf{216.3\text{ TFLOPs / req}}$（**算力消耗比 `70B Dense` 的 `688.1 TFLOPs` 还省 `-68.6%`！**）。

#### 表 1：四大主流企业模型架构核心参数、单词算力、KV 显存与单步 HBM 访存量精准对照表

| 模型家族与代表型号 (`FP8 W8A8`) | 总参数量 $P_{\text{total}}$ | 每词激活参数 $P_{\text{active}}$ | 权重显存 $M_{\text{weights}}$ | 单词 Prefill 算力 (`FLOPs/tok`) | 注意力机制与单词 `FP8 KV` 体积 | `64K` 单会话 `KV Cache` 显存 | 单步 Decode 最小权重读取量 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `Llama-3.3-70B` (`Dense`)** | `70.6 B` | `70.6 B` (`100%`) | `72.0 GB` | `141.2 GFLOPs` | `GQA-8` (`80`层) · **`160.0 KiB/tok`** | `10.00 GiB` | `72.0 GB / step` |
| **2. `Qwen3-235B-A22B` (`Mid MoE`)** | `235.0 B` | **`22.0 B` (`9.4%`)** | `240.0 GB` | **`44.0 GFLOPs` (`-68.8%`)** | `GQA-4` (`94`层) · **`94.0 KiB/tok`** | `5.88 GiB` | **`24.0 GB / step` (`B=1`)** |
| **3. `Llama-3.1-405B` (`Giant Dense`)** | `405.0 B` | `405.0 B` (`100%`) | `412.0 GB` | `810.0 GFLOPs` (`5.7×`) | `GQA-8` (`126`层) · **`252.0 KiB/tok`** | `15.75 GiB` | `412.0 GB / step` ⚠️ |
| **4. `DeepSeek-V3/R1 671B` (`Flagship MoE`)** | `671.0 B` | **`37.0 B` (`5.5%`)** | `671.0 GB` *(+14GB MTP)* | **`74.0 GFLOPs` (仅 `405B` 的 `9.1%`)** | **`MLA`** (`61`层) · **`34.31 KiB/tok`** | **`2.14 GiB` (`-86.4%`)** | **`38.5 GB / step` (`Wide-EP`)** |

---

### Q2：四大并行方案（`TP / PP / DP / EP`）与三大推理加速技术（`FP8/NVFP4 量化` · `Prefix Caching` · `MTP/EAGLE-3 投机解码`）该如何组合，才能避免“负向干扰”？

1. **并行切分选型红线（`TP` vs. `PP` vs. `Attention DP` vs. `Expert EP`）**：
   - **`TP`（张量并行）**：每层触发 `2` 次 `AllReduce`，**只允许在单机 `NVLink`（`≤8` 卡）或 `GB200 NVL72` 铜背板内使用**。对 `70B FP8`，在 `H200 (141GB)` 上用 **`TP=2`**（每副本占 2 卡，单机跑 4 个 `DP` 副本）比盲目跑 `TP=8` 的集群有效吞吐高 **`1.78×`**（消除了 8 卡同步空泡与小矩阵分片效率损失）。
   - **`PP`（流水线并行）**：仅在跨机无高速 RDMA 或必须把 `405B BF16` 塞进两台 `80GB H100` 时作为保底手段；在线低延迟流式服务中，`PP` 的微批次气泡会推高 `P99 ITL`，应优先用 **FP8 单机 `TP=8`**（对 `405B`）或 **`Attention DP × EP`**（对 `671B MoE`）替代 `PP`。
   - **`Attention DP × Expert EP`（稀疏 MoE 专属黄金法则）**：在 `671B MoE` 的 Decode 池中，注意力层采用 **`Attention DP`**（每张卡独立处理各自批次的请求，零跨卡 `AllReduce`，且本地维护仅 `34.3 KiB/tok` 的 `MLA KV Cache`），仅在 MoE 路由层通过 **`DeepEP IBGDA`（GPU 线程直接向网卡写门铃，`~8.2 µs`）+ 双微批乒乓计算通信重叠（隐藏 `84%` 耗时）+ `EPLB` 热门专家动态冗余副本** 执行 `All-to-All`。
2. **三大推理加速技术的协同与关断边界**：
   - **`Prefix Caching`（`SGLang RadixAttention / vLLM V1 + Envoy GIE EPP`）**：消减 `70%–90%` 重复系统提示词与多轮历史 Prefill 计算，直接将第三道算力水位线 $N_{\text{compute}}$ 压降 **`55%–72%`**。
   - **细粒度 `Block-Scaled FP8` / Blackwell `NVFP4`**：将模型权重、计算与 `KV Cache` 同步减半（或减至 `1/4`），同时压降 $N_{\text{mem}}, N_{\text{bw}}, N_{\text{compute}}$ 三道水位线。
   - **投机解码（`原生 MTP / EAGLE-3`）的“Batch=48 黄金关断线”**：投机解码通过单步前向同时验证 `k=3~4` 个候选词，将单流 `TPOT` 提速 **`1.82×–2.35×`**；但当单实例并发批次 $B_{\text{local}} > 48$ 时，验证 $4 \times 48 = 192$ 个 Token 会触碰 GPU 算力屋脊拐点（`Ridge Point ≈ 295 tok/pass`），此时必须在引擎配置 `speculative_disable_by_batch_size: 48` 自动切换回标准自回归解码。

---

## 📊 三、`200 QPS @ 16K` 生产负载下五种模型与并行配置方案 3 年 TCO 决算矩阵

| 评估维度 | 方案 1：`405B Dense FP8`<br>(`整机 TP=8 同池混部`) | 方案 2：`671B MoE FP8` 错误切分<br>(`跨双机 TP=16 混部` ❌) | 方案 3：`70B Dense FP8`<br>(`PD 分离: TP=2×DP + EAGLE-3`) | 方案 4：`Qwen3-235B-A22B MoE`<br>**(`单机内部 TP=4/EP=8 + MTP`)** | 方案 5：`DeepSeek 671B-A37B`<br>**(`非对称 PD + Attn-DP×EP + MTP`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **三道水位线 ($N_{\text{mem}} / N_{\text{bw}} / N_{\text{comp}}$)** | `56 / 88 / 96` 卡 | `32 / 80 / 64` 卡 | `22 / 20 / 24` 卡 | **`20 / 18 / 24` 卡** | **`28 / 32 / 36` 卡** |
| **最终配平 `H200 (141GB)` 卡数** | `96× H200` (`12`台) | `80× H200` (`10`台) | `24× H200` (`3`台) | **`24× H200` (`3`台 · 零跨机RDMA)** | **`36× H200` (`12P+24D` · 比405B省 `-62.5%`)** |
| **`P99 TTFT` 首字延迟 (`≤350ms`)** | `620.0 ms` ❌ | `890.0 ms` ❌ | `240.0 ms` ✅ | **`210.0 ms` ✅** | **`295.0 ms` ✅** |
| **`P99 TPOT / ITL` (`≤15ms`)** | `26.8 ms` ❌ | `68.5 ms` ❌ *(跨机AR)* | `11.8 ms` ✅ | **`9.2 ms` ✅（全场最快）** | **`13.8 ms` ✅（比错误TP16快 `4.96×`）** |
| **双 SLA 达标有效吞吐 (`Goodput`)** | `54.0%` | `28.5%` ❌ | `99.4%` | **`99.7%`** | **`99.5%`** |
| **模型复杂推理与代码能力档位** | 旗舰级 (`Tier-1`) | 旗舰级 (`Tier-1+`) | 主流级 (`Tier-2`) | **准旗舰级 (`Tier-1-`)** | **顶级旗舰级 (`Tier-1+`)** |
| **3 年全栈总成本 (`3-Year TCO`)** | `$6,263,424` | `$5,219,520` | `$1,565,856` | **`$1,565,856`（同 70B 成本享 235B 能力）** | **`$2,348,784`（比 405B Dense 净省 `$391.5万`）** |
| **单百万达标词成本 (`$/1M Goodput`)** | `$0.168 / 1M` | `$0.265 / 1M` | `$0.036 / 1M` | **`$0.034 / 1M`** | **`$0.051 / 1M`（比 405B 降低 `3.29×`）** |

---

## ✅ 四、生产落地核对清单（Pre-Production Checklist）

- [ ] **单机 8 卡无跨机 RDMA 环境，优先用 `Qwen3-235B-A22B FP8` 替代 `405B Dense`**：单机 8 张 `H200/MI300X` 即可完全装下 `240 GB` 权重，凭借 `22B` 极低激活参数实现 `<10 ms TPOT`，免除昂贵的跨机 RDMA 组网。
- [ ] **部署 `DeepSeek 671B` 严禁配置跨机 `TP=16`**：必须在 Decode 池启用 `Attention DP + Expert EP (DeepEP IBGDA)` + `EPLB` 动态专家负载均衡 + 原生 `MTP`。
- [ ] **对 `70B Dense FP8` 优先采用 `TP=2 × DP=4` 而非整机 `TP=8`**：只要两张 `H200 (282 GB)` 装得下权重与目标并发 KV，缩小 `TP` 度数能显著减少 NVLink 同步屏障并提升集群总 Goodput。
- [ ] **配置 `speculative_disable_by_batch_size: 48` 动态门控**：防止突发流量下投机解码草稿验证撑爆算力屋脊。
