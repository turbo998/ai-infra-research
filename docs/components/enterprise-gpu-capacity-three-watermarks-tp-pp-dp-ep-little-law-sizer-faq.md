# 企业大模型 GPU 容量估算“三道水位线（Three Watermarks）”与并行切分（`TP / PP / DP / EP`）黄金手算指南（#801）

> **Language / 语言**: **简体中文** | [English](./enterprise-gpu-capacity-three-watermarks-tp-pp-dp-ep-little-law-sizer-faq.en.md) · [📱 打开交互式 H5 精读与三道水位线算卡沙盘](../h5/gpu-capacity-three-watermarks-tp-pp-dp-ep-little-law-lab.html) · [🧮 打开独立交互计算器 (Sizer)](../reports/enterprise-gpu-capacity-three-watermarks-tp-pp-dp-ep-little-law-sizer.html) · [🃏 查看 7-Card 4:5 评测报告](../reports/enterprise-gpu-capacity-three-watermarks-tp-pp-dp-ep-little-law-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_gpu_capacity_three_watermarks_tp_pp_dp_ep_little_law_sizer/README.md) · [返回总目录](../full-catalog-zh.md)

![企业大模型 GPU 容量估算三道水位线与 TP/PP/DP/EP 并行切分黄金手算总览](../../assets/svg/enterprise-gpu-capacity-three-watermarks-tp-pp-dp-ep-little-law-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速览）

| 评估维度 | 误区方案 A：仅按“显存装得下模型权重”算卡 (`Watermark 1 Only` · 静态显存视角) | 误区方案 B：按稠密模型跨机 `TP=16/32` 切分大 MoE (`Cross-Node TP` · 通信阻塞) | 误区方案 C：单池混部 `PP=4 × TP=8` 流水线切分 (`Pipeline Bubble` · 微批气泡) | 黄金方案 D：**三道水位线取最大值 $\max(N_{\text{mem}}, N_{\text{bw}}, N_{\text{comp}})$ + `PD 分离 × Attention DP × Expert EP`** ✅ |
|---|---|---|---|---|
| **目标业务与 SLA 基准（可调）** | 部署满血 `DeepSeek-R1/V3 671B MoE (FP8)` 承载 **`300 QPS`**（平均输入 `8,192` / 输出 `1,024`，要求 `P99 TTFT ≤ 500ms`，`P99 TPOT ≤ 15.0ms`） | 同左（试图用 16–32 卡跨节点 `TP` 降低单步耗时，却撞上跨机 `AllReduce` 延迟墙） | 同左（试图用 `PP` 跨机切层，但在低批次实时请求下流水线气泡高达 `35%+`） | 同左（严格联立：**① 显存容量水位、② HBM 带宽最低 TPOT 水位、③ Little's Law 在途并发与算力水位**） |
| **水位线 ①：显存装得下 (`N_mem`)** | 仅算权重 `671 GB` + 小并发 KV = **`8× H200`（1 台节点）** | `16× H200` | `32× H200` | 计入 Little's Law 在途 `3,825` 并发请求的 **`1,210 GB` MLA KV Cache** 后，纯显存下界 $N_{\text{mem}} = \mathbf{16\times\text{ H200}}$ |
| **水位线 ②：HBM 带宽跑得快 (`N_bw`)** | 忽略带宽限制：单机 8 卡在 `300 QPS` 下 Decode `TPOT` 飙至 **`46.8 ms`** ❌ | 跨机 `TP=16` 每层 2 次跨网卡 `AllReduce` 阻塞，Decode `TPOT = 29.4 ms` ❌ | `PP=4` 气泡与微批切换导致 `TPOT = 21.5 ms` ❌ | 满足 `TPOT ≤ 15ms` 的单副本最小带宽切分度 $N_{\text{bw}} = \mathbf{16\times\text{ H200}}$（`EP=16` 专家并行，达成 **`12.4 ms` TPOT**） |
| **水位线 ③：并发算力吞得下 (`N_comp`)** | **漏算 `300 QPS × 8,192 = 2.46M tok/s` 的 Prefill 算力洪峰**，队列在 10 秒内雪崩超时（`TTFT > 14.2s` ❌） | `96× H200`（因跨机 TP 通信效率跌至 `42%`，被迫多买一倍卡） | `72× H200` | Prefill 需 **`16× H200`**（含 `70%` 前缀缓存折减）+ Decode 需 **`32× H200`**（2 组 `EP=16` 副本） $\implies N_{\text{comp}} = \mathbf{48\times\text{ H200}}$ |
| **端到端 SLA (`P99 TTFT` / `P99 TPOT`)** | `14,200 ms` ❌（排队雪崩）/ `46.8 ms` ❌ | `680 ms` ❌ / `29.4 ms` ❌ | `540 ms` ⚠️ / `21.5 ms` ❌ | **`350 ms` ✅ / `12.4 ms` ✅（`80.6 tok/s`，100% 满足双项 SLA）** |
| **最终定容卡数与 3 年总 TCO** | `8× H200`（**上线即雪崩不可用** ❌） | **`96× H200`（`$756.0万`）** | **`72× H200`（`$567.0万`）** | **`48× H200`（`16P:32D` · `$378.0万`，比跨机 TP 少买 48 卡 / 净省 `$378.0万 / -50.0%`）** |

---

## 2. 灵魂拷问 Q&A：为什么“一张 141GB H200 乘以 8 就能装下 671B 模型”，但生产跑 300 QPS 却必须配 48 张 H200？（Real-World Pain Points）

### Q1：架构师在白板上手算“一个模型到底需要多少张 GPU”时，必须依次验算哪三道物理水位线？
任何大模型上线生产，都同时受到 **显存容量（Bytes）、显存带宽（Bytes/s）和矩阵算力（FLOP/s）** 三大物理定律的制约。只算第 1 道水位线是新手最常见的灾难根源。标准 **三道水位线联立手算公式** 如下：

1. **第一道水位线（显存容量下界 $N_{\text{mem}}$ —— “能不能装得下权重 + 在途并发 KV Cache”？）**：
   - 先用 **Little's Law（利特尔法则）** 算出系统稳态同时在途的活跃请求数 $C_{\text{active}}$！
     设请求到达率为 $\lambda = 300\text{ QPS}$，单条请求的平均端到端驻留时间为：
     $$W = \text{TTFT} + L_{\text{out}} \times \text{TPOT} = 0.35\text{ s} + 1,024 \times 0.0124\text{ s} = \mathbf{12.75\text{ 秒}}$$
     因此，任何时刻集群内同时在途解码的请求数为：
     $$C_{\text{active}} = \lambda \times W = 300 \times 12.75 = \mathbf{3,825\text{ 个并发请求!}}$$
   - 每个在途请求平均持有 $L_{\text{avg}} = L_{\text{in}} + L_{\text{out}}/2 = 8,192 + 512 = 8,704$ 个 Token 的 KV Cache（计入 `70%` 共享系统前缀去重后，等效独立 Token 数为 $3,825 \times (8,192 \times 0.30 + 512) \approx \mathbf{11.36\text{M Tokens}}$）。
   - 对于 `DeepSeek 671B MLA (FP8, 35.16 KB/tok)`，仅在途 KV Cache 就要吃掉 $11.36\text{M} \times 35.16\text{ KB} \approx \mathbf{400\text{ GB}}$（若不开启前缀去重则高达 `1,210 GB`）！加上 `671 GB` 模型权重与 `15%` 运行时激活/通信缓冲区，单靠 `8× H200`（`1,128 GB`）一旦遇到并发脉冲立刻触发 KV 驱逐重算雪崩！

2. **第二道水位线（HBM 显存带宽与最低 TPOT 下界 $N_{\text{bw}}$ —— “单次生成 1 个词能不能跑进 `15ms`”？）**：
   - 自回归 Decode 每生成 1 个 Token，必须把所有激活参数的权重和当前批次的 KV Cache 从 HBM 完整读入寄存器一次：
     $$\text{TPOT}_{\text{min}}(N_{\text{group}}, B) = \frac{M_{\text{active\_weights}}(B) + B \cdot L_{\text{ctx}} \cdot \text{KV}_{\text{per\_tok}}}{N_{\text{group}} \cdot \text{BW}_{\text{eff, HBM}}} + T_{\text{comm}}(N_{\text{group}})$$
   - 对 `70B/405B 稠密模型`：每步必须读全部权重，靠机内 `TP=8`（NVLink `900 GB/s`）将单卡权重读取量摊薄为 $1/8$；
   - 对 `671B 稀疏 MoE 模型`：单 Token 仅激活 `37B` 参数，但当并发批次达到 $B \ge 64$ 时，`256` 个路由专家几乎被全部唤醒（需读取完整 `671 GB` 专家权重 + `KV Cache`）！若仅用单机 8 卡，每步需从单卡 HBM 搬运 $\approx 110\text{ GB}$ 数据，耗时超 `27ms`；必须采用 **双机 `EP=16`（16 卡专家并行）**，将单卡专家权重与 KV 读取量砍半，才能将 `P99 TPOT` 压到 **`12.4 ms`（$\le 15.0\text{ ms}$）**！

3. **第三道水位线（算力吞吐与 PD 分离水位 $N_{\text{comp}}$ —— “每秒涌入的 `2.46M` 输入 Token 算得完吗”？）**：
   - **Prefill 池算力账**：$\lambda \cdot L_{\text{in}} = 300 \times 8,192 = \mathbf{2,457,600\text{ input tok/s}}$。计入 `70%` 前缀缓存命中后，仍需每秒實打實计算 **`737,280 tok/s`** 的稠密 Prefill！单张 H200 在 `8K` 上下文下有效 Prefill 吞吐约为 `48,000 tok/s`，因此光 Prefill 池就必须独占：
     $$N_{\text{Prefill}} = \left\lceil \frac{737,280}{48,000} \right\rceil = \mathbf{16\times\text{ H200}} \quad (\text{2 台 8 卡节点})$$
   - **Decode 池并发账**：`3,825` 个在途并发请求，每组 `16× H200 (EP=16)` 在保持 `TPOT = 12.4ms` 下的最佳并发承载水位为 `1,920` 个请求，因此 Decode 池需要 $2 \times 16 = \mathbf{32\times\text{ H200}}$（4 台 8 卡节点）；
   - **三线合一终局定容**：
     $$N_{\text{total}} = N_{\text{Prefill}}(16) + N_{\text{Decode}}(32) = \mathbf{48\times\text{ H200}} \quad (\text{6 台节点，16P:32D 黄金配比!})$$

### Q2：`TP`（张量并行）、`PP`（流水线并行）、`DP`（注意力数据并行）与 `EP`（专家并行）四大并行方案的适用边界到底是什么？

| 并行方式 | 切分对象与通信原语 | 要求的物理网络层级 | 改善的核心指标 | 架构师选型红线 |
|---|---|---|---|---|
| **1. `TP`（Tensor Parallelism 张量并行）** | 切分每一层矩阵的行/列，每层需执行 **2 次同步 `AllReduce`** | **强制锁死在机内 `NVLink`（`900 GB/s`）或 `NVL72` 铜背板内** | 直接按 $1/\text{TP}$ 降低单步权重读取时间，**大幅压低单请求 `TPOT` 与 `TTFT`** | **稠密模型（`70B`）首选机内 `TP=4/8`**；**绝对禁止跨节点 over Ethernet/IB 跑高频 `TP`** |
| **2. `PP`（Pipeline Parallelism 流水线并行）** | 按层切分（如 80 层切给 2 台机器各 40 层），仅在层边界传微小的 **点对点 P2P 激活张量** | 普通 `100G/400G RoCE/IB` 甚至跨机柜即可跑 | **突破单机显存上限（装下 `405B` 稠密模型）** 且跨机通信量极小，提升高吞吐批处理容量 | **不改善单请求 `TPOT` 延迟**，且低并发下存在微批流水线气泡；适用于 **双机跑 `405B Dense`（`TP=8 × PP=2`）** |
| **3. `Attention DP`（注意力数据并行）** | 不同 GPU 处理不同的请求序列，**注意力层零跨卡通信** | 无通信开销 | **消除 MoE 模型在注意力层重复复制 KV Cache 的显存浪费**，线性放大并发容量 | **所有采用 `MLA`（如 DeepSeek）的模型在 Decode 阶段必选 `Attention DP`** |
| **4. `EP`（Expert Parallelism 专家并行）** | 将 `256` 个专家分摊到 $N$ 张卡上，每层通过 **`All-to-All` Dispatch & Combine** 分发 Token | 机内 `NVLink`、`NVL72` 或 `400G RoCEv2/IB + DeepEP` | 将单卡专家权重显存与带宽压力均摊至 $1/\text{EP}$，**是跑大规模稀疏 MoE 的唯一正道** | **MoE 黄金切分公式：注意力层跑 `DP`，FFN 专家层跑 `EP`（`Attention DP + Expert EP`）** |

---

## 3. 企业大模型三道水位线算卡与并行切分决策流图（Reference Architecture）

```mermaid
flowchart TD
    subgraph Step1["第一步：输入业务 QPS、序列长度 (L_in / L_out) 与双项延迟 SLA (TTFT / TPOT)"]
        A["示例输入: 300 QPS · L_in = 8,192 · L_out = 1,024<br/>SLA 红线: P99 TTFT ≤ 500ms · P99 TPOT ≤ 15.0ms · 前缀命中率 70%"]
    end

    subgraph Step2["第二步：联立计算三道物理水位线 (Three Physical Watermarks)"]
        W1["水位线 ① (显存容量 N_mem):<br/>Little's Law 在途并发 C = λ * (TTFT + L_out * TPOT) = 3,825 请求<br/>总显存 = 权重 (671GB) + 去重后在途 KV (400GB) + 15% 预留 -> N_mem = 16 卡"]
        W2["水位线 ② (HBM 带宽与最低 TPOT N_bw):<br/>保证高并发 Batch 下每步读取激活专家权重 + KV 耗时 ≤ 15.0ms<br/>单副本最小专家并行度 -> N_bw = 16 卡 (EP=16, 实测 TPOT = 12.4ms)"]
        W3["水位线 ③ (Prefill 算力与并发吞吐 N_comp):<br/>Prefill 净算力需求 = 300 * 8192 * (1 - 0.70) = 737.3K tok/s -> 16P (2节点)<br/>Decode 承载 3,825 并发需 2 组 EP=16 副本 -> 32D (4节点) -> N_comp = 48 卡"]
        A --> W1 & W2 & W3
    end

    subgraph Step3["第三步：按模型架构选择最佳 TP × PP × DP × EP 组合"]
        M1["70B Dense (Llama-3.3-70B FP8):<br/>机内 TP=4 或 TP=8 × 多副本 DP"]
        M2["405B Dense (Llama-3.1-405B FP8):<br/>机内 TP=8 (NVLink) × 跨机 PP=2 (P2P)"]
        M3["671B Sparse MoE (DeepSeek-R1/V3 FP8):<br/>16P:32D PD分离 × Attention DP × Expert EP=16/32<br/>终局定容: max(16, 16, 48) = 48x H200 ($378万 · 100% 达标 SLA)"]
        W1 & W2 & W3 --> M1 & M2 & M3
    end

    style Step2 fill:#eff6ff,stroke:#2563eb,stroke-width:2px
    style M3 fill:#ecfdf5,stroke:#059669,stroke-width:2px
```

---

## 4. 三大主流模型（`70B Dense` / `405B Dense` / `671B MoE`）在 `300 QPS` 下的三道水位线与最佳切分总表

| 模型规格 (`FP8` 量化 · `300 QPS` · `8K in / 1K out`) | 水位线 ①：纯显存下界 ($N_{\text{mem}}$) | 水位线 ②：单副本带宽下界 ($N_{\text{bw}}$) | 水位线 ③：并发与算力终局卡数 ($N_{\text{final}}$) | 推荐黄金并行切分组合 (`TP / PP / DP / EP`) | 实测 `P99 TTFT` / `P99 TPOT` 与 3 年 TCO |
|---|---|---|---|---|---|
| **`70B Dense` (`Llama-3.3-70B` · `GQA-8`)** | `8× H200` | `4× H200`（`TP=4`） | **`32× H200`（`12P : 20D`）** | **机内 `TP=4` × `DP=8` 副本**（严禁跨机 TP） | `210 ms` / `9.4 ms` · **`$252.0万`** |
| **`405B Dense` (`Llama-3.1-405B` · `GQA-8`)** | `16× H200` | `16× H200`（双机） | **`96× H200`（`32P : 64D`）** | **机内 `TP=8`（NVLink）× 跨机 `PP=2`（RDMA）× `DP=6`** | `420 ms` / `14.6 ms` · **`$756.0万`** |
| **`671B MoE` (`DeepSeek-R1/V3` · `MLA` · `37B` 激活)** | `16× H200` | `16× H200`（`EP=16`） | **`48× H200`（`16P : 32D`）** ✅ | **PD 分离 + `Attention DP=16` × `Expert EP=16`（2 组 Decode 池）** | **`350 ms` / `12.4 ms` · `$378.0万`（比 `405B` 省一半卡！）** |

---

## 5. 生产落地核对清单（Pre-Production Solution Architect Checklist）

- [ ] **1. 严禁用“模型权重显存 ÷ 单卡显存”直接作为采购卡数**：必须先用 **Little's Law ($C = \lambda \cdot W$)** 算出高峰期同时在途的请求总数与总 KV 显存，再校验 Prefill 每秒输入 Token 算力需求。
- [ ] **2. 严禁跨节点运行高频 `TP`（张量并行）**：`TP` 必须严格限制在单机 8 卡 `NVLink`（或 `GB200 NVL72` 机柜铜背板）内部；跨节点扩展稠密模型用 **`PP`（流水线并行）**，跨节点扩展稀疏 MoE 模型用 **`Attention DP + Expert EP`**。
- [ ] **3. 预留 `15%–20%` 显存安全水位给 CUDA Graph、NCCL 通信缓冲区与碎片预留**：生产配置 `gpu_memory_utilization` 建议锁定在 **`0.88–0.90`**，切勿设为 `0.98+` 引发突发长序列 OOM。
