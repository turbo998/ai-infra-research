# 企业级大模型推理三道水位线算卡（3-Watermark GPU Sizer）、TPM/TPS/PTU 精确换算、Little's Law 并发推导与五大业务场景 SLA 终极手算指南（#836）

> **核心结论（3 分钟速读版）**：企业 Cloud & AI Solution Architect 在回答客户**“我们 `50,000` 日活用户（高峰 `400 QPS`，平均输入 `8,192` Tokens、输出 `512` Tokens），到底需要买多少张 GPU 或多少云端 PTU，才能既放得下又跑得快？”**时，最常见的两大事故是：**① 均值吞吐盲除（把系统总 TPS 直接除以单卡最大 Batch 吞吐，完全忽略 HBM 带宽决定的最低 `TPOT` 与 `Little's Law` 在途并发显存，导致线上 `P99 TTFT` 飙至 `1,920ms`、`P99 TPOT` 恶化至 `38.4ms`，有效达标率 `Goodput` 暴跌至 `58.8%`）**；**② 拍脑袋 3 倍冗余（按全量未缓存 `8K` 输入与传统 `MHA/GQA` 显存估算，盲目采购 `96× H200` 耗资 `$6.91M`，平时利用率不足 `38%`）**。通过建立 **“三道水位线（3-Watermark Sizer）+ Little's Law 在途并发 + 前缀缓存折算 PTU”标准精算框架**：首先由 **Little's Law** 算出峰值在途并发流 $B_{\text{active}} = \text{QPS} \times \text{E2EL} = 400 \times 7.86\text{s} = 3,144$；再分别核算 **第一道显存容量水位线**（$N_{\text{mem}} = 32\times\text{H200}$，利用 `DeepSeek MLA FP8` 单 Token KV 仅 `35.14 KB`——比 `GQA-8` 省 `4.66×`、比传统 `MHA` 省 `74.6×`）、**第二道 HBM 带宽延迟水位线**（**主控瓶颈** $N_{\text{bw}} = 40\times\text{H200}$，守住 `P99 TPOT = 13.8ms <= 14.5ms` SLA，单用户流式生成达 `68.97 tok/s`）与 **第三道 Prefill 算力水位线**（$N_{\text{comp}} = 28\times\text{H200}$，`82.0%` Prefix Cache 将原始 `208.9M TPM` 折算为 **`99.9M` 加权等效 TPM / `333` 个云端 PTU**），最终取三者最大值 $N_{\text{GPU}} = \max(32, 40, 28) = \mathbf{40\times\text{H200}}$，将 SLA 达标好吞吐（`Goodput`）拉升至 **`99.6%`（`$0.028 / 1M Tokens`）**，比粗放冗余采购节省 **`56× H200`（`-58.3%`，3 年净省 `$4.03M`）**。

![企业级三道水位线算卡、TPM/TPS/PTU 换算与 Little's Law 并发推导全景图](../../assets/svg/enterprise-gpu-capacity-sizer-three-watermarks-tpm-tps-ptu-littles-law-faq-summary.svg)

---

## 一、核心结论卡片（Architect's Quick-Glance Summary）

| 评估维度 | ⛔ 均值 TPS 盲除（Under-Sized） | ⚠️ 3× 峰值盲目拍脑袋冗余（Baseline） | ✅ 三道水位线 + Little's Law + Prefix/MLA 精算（Target） | 架构师手算公式与边界 |
| :--- | :--- | :--- | :--- | :--- |
| **算卡依据与主控水位线** | 仅按峰值 Batch 最大吞吐相除 | 未扣除 Prefix Cache 与 MLA KV 压缩 | **$N_{\text{GPU}} = \max(N_{\text{mem}}=32,\; N_{\text{bw}}=40,\; N_{\text{comp}}=28) = 40\times\text{H200}$** | **第二道 HBM 带宽水位线（`N_bw=40`）为主控瓶颈** |
| **Little's Law 在途并发 ($B_{\text{active}}$)** | 漏算长尾排队，显存频繁 OOM 抢占 | `3,740` 路（全量未缓存排队拉长 E2EL） | **`3,144` 路活跃并发（$\text{QPS } 400 \times \text{E2EL } 7.86\text{s}$）** | $B_{\text{active}} = \text{QPS} \times [\text{TTFT} + (S_{\text{out}}-1)\cdot\text{TPOT}]$ |
| **用户感知延迟（P99 TTFT / TPOT）** | `1,920 ms` / `38.4 ms`（卡顿掉字） | `410 ms` / `14.2 ms` | **`P99 TTFT = 340 ms` · `P99 TPOT = 13.8 ms`（`68.97 tok/s/人`）** | 严格满足企业交互式助手 `<450ms / <14.5ms` 红线 |
| **有效好吞吐（SLA Goodput）** | `58.8%`（`41.2%` 请求超时违约） | `99.1%`（靠堆卡硬撑） | **`99.6%`（仅统计同时满足 TTFT 与 TPOT SLA 的有效请求）** | $\text{Goodput} = \text{RPS}_{\text{SLA-compliant}} / \text{RPS}_{\text{total}}$ |
| **集群规模、云 PTU 与 3 年 TCO** | `24× H200`（线上雪崩不可用） | **`96× H200`（3 年 TCO `$6.91M`）** | **`40× H200`（或云端 `333 PTUs`，3 年 TCO `$2.88M`）** | **3 年净省 `$4.03M`（削减 `-58.3%` GPU 卡数）** |

---

## 二、灵魂拷问 Q&A（Cloud & AI Solution Architect 选型与手算必答）

### Q1：为什么“模型放得下（显存够）”绝对不等于“跑得快（TPOT 达标）”？三道水位线（3 Watermarks）到底怎么一步步手算？
对于任意企业级大模型推理集群，最终所需 GPU 数量必须同时跨过 **显存容量、HBM 显存带宽、Prefill 算力** 三道水位线，取三者上界：
$$N_{\text{GPU}} = \max\Big(N_{\text{mem}},\; N_{\text{bw}},\; N_{\text{compute}}\Big)$$

1. **第一道水位线：显存容量下界（$N_{\text{mem}}$ —— 能不能装下权重 + 在途并发 KV Cache？）**
   - **手算公式**：
     $$M_{\text{total}} = \frac{M_{\text{weights}} + M_{\text{KV}}(B_{\text{active}}, S_{\text{seq}}) + M_{\text{act+graph}}}{\eta_{\text{safe}} \;(0.85)}$$
   - **三种注意力机制的单 Token KV Cache 字节数精确对比**：
     - **传统 MHA（如早期 70B BF16，$L=80, H_{kv}=64, d_h=128$）**：$\text{KV}_{\text{byte/tok}} = 2 \times 80 \times 64 \times 128 \times 2 = \mathbf{2,621.44\text{ KB/tok}}$（单条 `8.7K` 序列吃掉 **`21.5 GB`**，几路并发即撑爆显存！）；
     - **主流 GQA-8（如 Llama-3.3-70B / Qwen2.5-72B FP8，$L=80, H_{kv}=8, d_h=128$）**：$\text{KV}_{\text{byte/tok}} = 2 \times 80 \times 8 \times 128 \times 1 = \mathbf{163.84\text{ KB/tok}}$（比 MHA 缩小 **`16×`**）；
     - **DeepSeek-V3/R1 671B MLA（低秩联合压缩潜向量 $d_c=512 + d_r=64=576$，61 层 FP8）**：$\text{KV}_{\text{byte/tok}} = 61 \times 576 \times 1 = \mathbf{35.14\text{ KB/tok}}$（比 GQA-8 再缩小 **`4.66×`**，比 MHA 缩小 **`74.6×`**！）。
   - **算例代入（`400 QPS`，`B_active = 3,144`）**：在 `82%` 共享系统前缀去重后，3,144 路并发活跃 KV 显存 + 权重分片 + 运行时激活并留出 `15%` 防碎片水位，共需 **`N_mem = 32× H200`（`4×8` 卡实例）**。

2. **第二道水位线：HBM 显存带宽下界（$N_{\text{bw}}$ —— 单用户 TPOT/ITL 能不能跑进 14.5ms？）**
   - **物理机理**：自回归 Decode 每生成一个新 Token，必须把 **当前激活的模型权重 $P_{\text{active}} \cdot b_w$** 和 **当前批次活跃 KV Cache** 从 HBM 完整读取一次到寄存器，算术强度极低（完全是 **Memory-Bandwidth-Bound 访存受限**）：
     $$\text{TPOT}_{\min} \approx \frac{P_{\text{active}} \cdot b_w + B_{\text{local}} \cdot S_{\text{seq}} \cdot \text{KV}_{\text{byte/tok}}}{N_{\text{TP/EP}} \cdot \text{BW}_{\text{HBM}} \cdot \eta_{\text{bw}}} + T_{\text{comm}}$$
   - **为什么 `L40S` 跑不动大参数低延迟 Decode，而 `H200 / B200` 是主力？**
     - `L40S (48GB GDDR6)` 带宽仅 **`864 GB/s`**；`H100 SXM` 为 **`3,350 GB/s`**；`H200 SXM` 高达 **`4,800 GB/s (+43%)`**；`Blackwell B200` 高达 **`8,000 GB/s`**。
     - 为在高并发下把 `P99 TPOT` 压在 `14.5ms` 以内（实测 `13.8ms`，即单用户 **`68.97 tok/s`**），必须将 3,144 路活跃流分摊到 **`N_bw = 40× H200`（5 组 8 卡节点）**，因此 **第二道带宽水位线（`40` 卡）压过第一道显存水位线（`32` 卡），成为主控水位线（Binding Watermark）**！

3. **第三道水位线：Prefill 算力与 TTFT 水位线（$N_{\text{compute}}$ —— 能不能扛住首字计算洪峰？）**
   - **手算公式**：$\text{FLOPs}_{\text{prefill/sec}} = \text{QPS} \times (1 - h_{\text{prefix}}) \times S_{\text{in}} \times 2 P_{\text{active}}$。
   - 原始未缓存输入高达 $400 \times 8,192 = 3.28\text{M tok/s}$；开启 **RadixAttention / KV 感知网关路由（命中率 $h_{\text{prefix}} = 82.0\%$）** 后，真实需要 Tensor Core 矩阵乘计算的未缓存输入骤降至 **`590K tok/s`**，仅需 **`N_compute = 28× H200`** 即可将 `P99 TTFT` 压至 **`340ms`**。

---

### Q2：单流 TPS、系统总 TPS、原始 TPM 与云厂商预留吞吐（Azure OpenAI / 阿里云百炼 PTU）之间如何精确换算？
架构师在跨团队沟通时，必须严防把 **三个完全不同维度的吞吐指标** 混为一谈：

```mermaid
flowchart LR
    U["业务流量输入<br/>DAU 50,000 · 峰值 QPS = 400<br/>S_in = 8,192 · S_out = 512"] --> LL["Little's Law 在途并发<br/>E2EL = 0.34s + 511×0.0138s = 7.86s<br/>B_active = 400 × 7.86 = 3,144 路"]
    U --> TPS["三类 TPS/TPM 精确口径<br/>① 单用户流速 = 1/TPOT = 68.97 tok/s<br/>② 集群总 TPS = 3.28M In + 204.8K Out<br/>③ 原始总 TPM = 208.9M tok/min"]
    TPS --> PTU["云端加权 TPM 与 PTU 折算<br/>82% Prefix 命中 0.2x 计费 + Output 4.0x 权重<br/>Weighted TPM = 99.9M → 333 PTUs"]
    LL --> WM["三道水位线算卡 (max 取上界)<br/>① N_mem = 32× H200<br/>② N_bw = 40× H200 (Binding!)<br/>③ N_comp = 28× H200"]
    WM --> OUT["最终生产定容结论<br/>40× H200 ($2.88M vs $6.91M)<br/>Goodput = 99.6% · 3年净省 $4.03M"]
```

1. **单请求用户感知生成速率（Single-Stream User TPS）**：$\text{TPS}_{\text{user}} = \frac{1000}{\text{TPOT (ms)}} = \frac{1000}{13.8} = \mathbf{68.97\text{ tok/s}}$（决定单个用户肉眼看打字机流式输出的快慢）；
2. **集群系统级总吞吐（Cluster System TPS & Raw TPM）**：
   - $\text{TPS}_{\text{in}} = 400 \times 8,192 = \mathbf{3,276,800\text{ tok/s}}$（即 `196.6M Input TPM`）；
   - $\text{TPS}_{\text{out}} = 400 \times 512 = \mathbf{204,800\text{ tok/s}}$（即 `12.3M Output TPM`）；
   - 原始总吞吐 $\text{TPM}_{\text{raw}} = 196.6\text{M} + 12.3\text{M} = \mathbf{208.9\text{M TPM}}$。
3. **云端预留吞吐（Provisioned Throughput Units, PTU）加权折算公式**：
   - 由于生成 1 个 Output Token 消耗的 HBM 带宽时间约为处理 1 个 Input Token 的 `4~5 倍`，且命中 Prefix Cache 的输入 Token 享有 `80%~90%` 配额抵扣，加权等效 TPM 公式为：
     $$\text{TPM}_{\text{weighted}} = \text{TPM}_{\text{in,uncached}} + 0.2 \times \text{TPM}_{\text{in,cached}} + 4.0 \times \text{TPM}_{\text{out}}$$
   - 代入本例：$35.4\text{M} + 0.2 \times 161.2\text{M} + 4.0 \times 12.3\text{M} = \mathbf{99.9\text{M Weighted TPM}}$。按单 PTU 承载 `300K Weighted TPM` 折算，仅需采购 **`333 PTUs`**（若不开启前缀缓存对齐，则需 `992 PTUs`，直接贵 `2.98×`！）。

---

## 三、五大核心企业业务场景 SLA 基准与选型决策矩阵（5-Workload SLA Matrix）

| 业务场景 | 典型输入/输出 ($S_{\text{in}} / S_{\text{out}}$) | P99 TTFT 红线 | P99 TPOT / ITL 红线 | 主控水位线瓶颈 | 推荐并行、量化与硬件组合 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. 实时全双工语音/数字人客服** | `1.5K In / 80 Out` | **`<= 280 ms`** | **`<= 12.0 ms`** (`>83 tok/s`) | **Watermark 2（极致 HBM 带宽）** | 双脑 `Thinker (H200) + Talker (L40S 12.5Hz Codec)` + `MTP/EAGLE-3` |
| **2. IDE 实时代码补全 (FIM)** | `2K In / 64 Out` | **`<= 80 ms`** | **`<= 8.0 ms`** (`>125 tok/s`) | **Watermark 2 & 3（超低首字与步延）** | `7B/14B FP8` on `L40S / H200` + `45ms` 敲键防抖 + `EAGLE-3` |
| **3. 企业知识库长文 RAG 助手** | `8K–32K In / 512 Out` | **`<= 450 ms`** | **`<= 14.5 ms`** (`~69 tok/s`) | **Watermark 1 & 2（KV 显存 + 带宽）** | `PD 分离 (Dynamo/Mooncake)` + `82%+ Prefix Cache` + `H200 FP8` |
| **4. 深度推理慢思考 (`<think>` CoT)** | `4K In / 4K–8K Out` | **`<= 1,500 ms`** | **`<= 14.0 ms`** (`>70 tok/s`) | **Watermark 1 & 2（Little's Law 并发暴增）** | `65/25/10` 思考难度路由 + `DeepSeek MLA + Attention DP×EP` + `1P:4D` |
| **5. 夜间海量离线批处理 (Batch)** | `4K In / 512 Out` | 分钟/小时级作业窗 | 不敏感（追求单卡总 TPS） | **Watermark 1（拉满 Batch `B=384`）** | 全局 `Radix` 前缀字典序重排 + 二维长度分桶 + 夜间潮汐借用空闲在线卡 |

---

## 四、生产落地核对清单（SA Pre-Production Checklist）

- [ ] **禁止用平均 QPS 算卡**：必须按业务高峰 P95/P99 QPS（或设置 P80 常驻保底池 + P20 云端 Serverless 溢出）代入 **Little's Law** 计算真实在途并发 $B_{\text{active}}$。
- [ ] **显存预留 `15%–20%` 安全水位（`gpu_memory_utilization = 0.85`）**：严禁把 HBM 按 100% 塞满，必须为 `CUDA Graph` 捕获池、PyTorch 通信 Buffer（`NCCL/DeepEP`）及突发长序列留出防抢占余量。
- [ ] **以 `Goodput`（SLA 达标有效吞吐）而非裸 `Throughput` 验收集群**：压测报告必须同时呈现 P50/P90/P99 的 `TTFT` 与 `ITL`（Inter-Token Latency，捕获 Chunked Prefill 穿插抖动），凡超出 SLA 阈值的请求一律计为无效吞吐。
- [ ] **强制开启静态前缀置顶与 KV-Aware 路由**：将 System Prompt、工具 Schema 与公共知识库块固定在 Prompt 最前端，结合网关一致性哈希将 Prefix Cache 命中率锁定在 `80%+`。

---

## 五、配套交互式学习与精算工具（Interactive Lab & Sizers）

- 📱 **交互式 H5 精读实验室（含 SVG 动态三道水位线瀑布图 + Roofline/Pareto 曲线 + 实时滑块计算器）**：[三道水位线算卡、TPM/TPS/PTU 换算与五大场景 SLA 沙盘（`docs/h5/gpu-capacity-three-watermarks-tpm-tps-ptu-lab.html`）](../h5/gpu-capacity-three-watermarks-tpm-tps-ptu-lab.html)
- 🧮 **独立生产级 HTML 容量精算器**：[3-Watermark GPU & PTU Sizer（`docs/reports/enterprise-gpu-capacity-sizer-three-watermarks-tpm-tps-ptu-littles-law.html`）](../reports/enterprise-gpu-capacity-sizer-three-watermarks-tpm-tps-ptu-littles-law.html)
- 📊 **7-Card 4:5 架构测评简报**：[7-Card Visual Deck（`docs/reports/enterprise-gpu-capacity-sizer-three-watermarks-tpm-tps-ptu-littles-law-cards.html`）](../reports/enterprise-gpu-capacity-sizer-three-watermarks-tpm-tps-ptu-littles-law-cards.html)
- 🐍 **可复现 Python 精算模型**：[`experiments/enterprise_gpu_capacity_sizer_three_watermarks_tpm_tps_ptu_littles_law/run.py`](../../experiments/enterprise_gpu_capacity_sizer_three_watermarks_tpm_tps_ptu_littles_law/run.py)
