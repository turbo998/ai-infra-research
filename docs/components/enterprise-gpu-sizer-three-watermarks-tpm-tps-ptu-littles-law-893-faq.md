# 企业级 GPU 容量估算（三道水位线 Sizer）、`TPM / TPS / 云端 PTU` 精确换算、`Little's Law` 在途并发推导与五大业务场景 SLA 定容圣经（`#893`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-faq.en.md`)](enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#508`)**: **[打开三道水位线 GPU Sizer、TPM/TPS/PTU 换算与五大场景 SLA 交互计算器 H5](../h5/gpu-sizer-three-watermarks-tpm-tps-ptu-893-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-sizer.html](../reports/enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-cards.html](../reports/enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [PD 分离与跨机 KV RDMA 手算 (`#890`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq.md) · [TP/PP/DP/EP 并行与投机解码 (`#891`)](enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-faq.md) · [NVLink vs. IB/RoCEv2 网络 (`#892`)](enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-faq.md)

![Enterprise Three-Watermark GPU Sizer, TPM/TPS/PTU Math & Little's Law Summary](../../assets/svg/enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-faq-summary.svg)

---

## 📌 核心结论速览（Executive Summary）

客户最常问解决方案架构师（SA）的一句话是：**“我有 `X` 个并发用户 / `Y` QPS，跑 `70B` 或 `DeepSeek 671B` 模型，到底需要买多少张 GPU（或多少个云端 PTU）才能既放得下、又跑得快？”**
如果只按“模型权重除以单卡显存”拍脑袋算卡，上线后 100% 会在高峰期发生 KV 显存打满驱逐、流式吐字跌破 5 token/s 或云端 HTTP 429 限流。本篇给出架构师随身必背的 **三道水位线算卡法则、TPM/TPS/PTU 换算闭环与五大场景 SLA 基准**：

1. **三道水位线取最大值定律：$N_{\text{GPU}} = \max\left(N_{\text{mem}}, N_{\text{bw}}, N_{\text{comp}}\right)$**：
   - **第一道水线（显存容量 $N_{\text{mem}}$：“放得下”）**：总权重 $M_{\text{weight}}$ + **Little's Law 在途并发 KV 显存** $M_{\text{KV}}$ + 运行时激活/CUDA Graph 预留，除以单卡安全规划上限（`85%` HBM）；
   - **第二道水线（HBM 带宽与最低 TPOT $N_{\text{bw}}$：“吐得快”）**：每步 Decode 必须在目标 $\text{TPOT}_{\text{SLA}}$（如 `14 ms`）内把激活权重 $M_{\text{active}}$ 与在途 KV 全部从 HBM 读进 Tensor Core 一遍；
   - **第三道水线（并发算力与首字吞吐 $N_{\text{comp}}$：“接得住”）**：集群有效 FP8/NVFP4 算力必须大于每秒未命中前缀的输入 Token 与输出 Token 所需的总 FLOPs/s。
2. **严禁混淆三个速度口径：单流吐字速（$1/\text{TPOT}$）$\neq$ 系统总吞吐（$\text{TPS}$）$\neq$ 云端计费归一化吞吐（$\text{Weighted TPM / PTU}$）**：
   - 在公有云预留吞吐（Azure AI Foundry PTU / AWS Bedrock / 阿里云百炼）中，**`1` 个输出 Token 消耗的预留配额等于 `4` 个未缓存输入 Token（$W_{\text{out}} = 4.0\times$）**，而命中前缀缓存的输入 Token 享受 **`80%` 抵扣（权重 `0.20×`）**！开启 `82%` 前缀缓存可将所需购买的 PTU 数量从 `768 PTUs` 直接压降至 **`333 PTUs`（立省 `-56.6%` 云账单）**。
3. **400 QPS @ 8K 输入 / 512 输出生产算例结论**：通过 **`MLA FP8`（单词 KV 从 `163.84 KB` 压至 `35.14 KB`）+ `82%` 全局前缀缓存 + 快慢车道物理隔离（剥离 `45s` 长思维链 CoT 请求）**，将决定生死的最高水位线 $\max(N_{\text{mem}}=32, N_{\text{bw}}=40, N_{\text{comp}}=28) = \mathbf{40\times\text{H200}}$ 从未优化基线的 `96× H200` 压降 **`-58.3%`（3 年净省 `$4.03M`）**。

| 核心规划指标（`400 QPS` · `8,192 In / 512 Out` · `SLA: TTFT ≤ 400ms, ITL ≤ 15ms`） | ⛔ 反模式：仅按权重拍脑袋或未开 Prefix Cache / MLA（混跑长尾 CoT） | ☁️ 云端托管：开启 `82%` 前缀缓存折算预留吞吐（`PTU`） | ✅ 自建推荐：三道水位线精算（`40× H200` + `MLA FP8` + `82%` 缓存 + 快慢分池） | 架构师决策依据 |
| :--- | :--- | :--- | :--- | :--- |
| **Little's Law 在途活跃并发 $B_{\text{active}}$** | `1,840` 路（被 `15%` 慢思考长尾请求拖高 `E2EL`） | `3,012` 路（云端网关托管） | **`2,940` 路（快道 `E2EL = 7.35s`，慢道独立池 + 投机提速）** | **消除长尾队头阻塞** |
| **集群并发 KV 显存总占用 $M_{\text{KV}}$** | `2,568 GB`（`GQA-8` + 长尾堆积） | 云端托管 | **`446.2 GB`（`MLA FP8 35.14 KB/tok` 压缩 `4.66×`）** | **KV 显存占用直降 `-82.6%`** |
| **云端归一化吞吐 $\text{TPM}_{\text{norm}}$ 与 PTU 数** | `230.4M TPM`（需 **`768 PTUs`** = `$6.64M / 3年`） | **`99.9M TPM`（需 `333 PTUs` = `$2.88M / 3年`）** | 等效承载 `99.9M Weighted TPM` | **前缀缓存抵扣省 `-56.6%` PTU** |
| **三道水位线算卡 $(N_{\text{mem}}, N_{\text{bw}}, N_{\text{comp}})$** | `max(96, 72, 88) = 96× H200`（**`$6.91M`**） | 免运维（`333 PTUs`） | **`max(32, 40, 28) = 40× H200`（`$2.88M`，由带宽水线 $N_{\text{bw}}$ 主导）** | **省 `56` 张 H200（`-58.3%` / `-$4.03M`）** |

---

## Q1：“模型需要多少张 GPU 放得下且跑得快？”——三道水位线完整手算公式

任何生产集群的 GPU 数量都必须同时跨过 **显存容量、HBM 访存带宽、算力吞吐** 三道物理水线，取三者最大值：

$$N_{\text{GPU}} = \max\Big(\underbrace{N_{\text{mem}}}_{\text{① 显存装得下}}, \;\underbrace{N_{\text{bw}}}_{\text{② 吐字足够快}}, \;\underbrace{N_{\text{comp}}}_{\text{③ 首字/吞吐接得住}}\Big)$$

### 第一步：先用 Little's Law（利特尔法则）算出集群里同时在途的请求数 $B_{\text{active}}$

这是 90% 初级估算表漏掉的关键步！`400 QPS` 绝不代表集群里同时只有 `400` 个请求——每个请求从进入系统到吐完 `512` 个输出词需要驻留 $\text{E2EL}$ 秒：

$$\text{E2EL} = \text{TTFT} + S_{\text{out}} \times \text{TPOT} = 0.27\text{ s} + 512 \times 0.0138\text{ s} = \mathbf{7.34\text{ s}}$$

$$B_{\text{active}} = \text{QPS} \times \text{E2EL} = 400 \times 7.34\text{ s} = \mathbf{2,936\text{ 路同时在途会话！}}$$

### 第二步：手算第一道水位线——显存容量水线 $N_{\text{mem}}$（“放得下”）

- **并发 KV Cache 总显存 $M_{\text{KV}}$**（在途请求平均处于生成中点，有效序列长度为 $S_{\text{eff}} \approx S_{\text{in}}(1 - 0.5 r_{\text{hit,share}}) + S_{\text{out}}/2 \approx 4,320$ 词，代入 `DeepSeek MLA FP8 35.14 KB/tok`）：
  $$M_{\text{KV}} = 2,936 \times 4,320 \times 35.14\text{ KB} \approx \mathbf{445.6\text{ GB}}$$
- **模型权重与运行时总显存**：设部署 `5` 组模型副本（如 `70B FP8` 每组 `72 GB` 或 `671B MoE` 分片，加 `15%` 激活与 CUDA Graph 预留，单卡 `H200 141 GB` 按 `85% = 119.85 GB` 安全上限计）：
  $$N_{\text{mem}} = \left\lceil \frac{M_{\text{weights, total}} + M_{\text{KV}} + M_{\text{act}}}{0.85 \times M_{\text{HBM/GPU}}} \right\rceil = \mathbf{32\text{ 张 H200}}$$

### 第三步：手算第二道水位线——HBM 带宽水线 $N_{\text{bw}}$（“吐得快”）

Decode 每走一步（耗时必须 $\le \text{TPOT}_{\text{SLA}} = 13.8\text{ ms}$），全集群 GPU 必须把驻留的激活权重与 `445.6 GB` 在途 KV 从 HBM 中完整读取一遍（设有效带宽利用率 $\eta_{\text{bw}} = 0.72$，单张 H200 带宽 $BW_{\text{HBM}} = 4.8\text{ TB/s}$）：

$$N_{\text{bw}} = \left\lceil \frac{M_{\text{weights, active\_step}} + M_{\text{KV}}}{\eta_{\text{bw}} \cdot BW_{\text{HBM}} \cdot (\text{TPOT}_{\text{SLA}} - T_{\text{comm}})} \right\rceil = \mathbf{40\text{ 张 H200}} \quad (\text{当前瓶颈水线！})$$

### 第四步：手算第三道水位线——算力吞吐水线 $N_{\text{comp}}$（“接得住”）

每秒需要完成的有效矩阵乘算力（含未命中前缀缓存的 `(1 - 0.82) = 18%` 输入词 Prefill + 全量输出词 Decode，激活参数 $P_{\text{active}} = 37\text{B–}70\text{B}$）：

$$\text{FLOPs/s}_{\text{total}} = \text{QPS} \times 2 P_{\text{active}} \times \left[S_{\text{in}}(1 - r_{\text{hit}}) + S_{\text{out}}\right] \implies N_{\text{comp}} = \left\lceil \frac{\text{FLOPs/s}_{\text{total}}}{\eta_{\text{comp}} \cdot \text{TFLOPS}_{\text{GPU}}} \right\rceil = \mathbf{28\text{ 张 H200}}$$

**最终裁定**：$N_{\text{GPU}} = \max(32, 40, 28) = \mathbf{40\text{ 张 H200}}$！

---

## Q2：单流速度（$1/\text{TPOT}$）、系统总 TPS、原始 TPM 与云端预留吞吐（PTU）怎么精确换算？

```mermaid
flowchart LR
    QPS["业务峰值流量<br/>400 QPS<br/>S_in=8,192 · S_out=512"] --> TPS["1. 系统总吞吐 (Cluster TPS)<br/>• 输入 TPS_in = 400 × 8,192 = 3.28M tok/s<br/>• 输出 TPS_out = 400 × 512 = 204.8K tok/s"]
    QPS --> LL["2. Little's Law 在途并发<br/>E2EL = 0.27s + 512×13.8ms = 7.34s<br/>B_active = 400 × 7.34s = 2,936 路"]
    TPS --> RAW["3. 原始未加权 TPM (Raw TPM)<br/>60 × (3.28M + 0.205M)<br/>= 208.9M Raw Tokens/min"]
    RAW --> PTU["4. 云端 PTU 归一化加权 TPM<br/>Cached In(0.2×) + Uncached(1×) + Out(4×)<br/>= 99.9M Weighted TPM ➔ 333 PTUs"]
```

### 云端预留吞吐（PTU）精确换算公式（含输出 `4×` 权重与前缀缓存 `80%` 抵扣）

在 Azure AI Foundry / AWS Bedrock / 阿里云百炼采购 PTU 时，**绝对不能把输入和输出 Token 1:1 直接相加**！因为生成 1 个输出 Token 消耗的 HBM 带宽时间约为处理 1 个输入 Token 的 `4` 倍，云厂商统一按 **归一化加权 TPM（Normalized / Weighted TPM）** 扣减 PTU 配额：

$$\text{TPM}_{\text{norm}} = 60 \times \text{QPS} \times \Big[\underbrace{S_{\text{in}}(1 - r_{\text{hit}}) \times 1.0}_{\text{未命中输入 (1.0×)}} + \underbrace{S_{\text{in}} \cdot r_{\text{hit}} \times 0.20}_{\text{命中前缀缓存输入 (0.2×)}} + \underbrace{S_{\text{out}} \times 4.0}_{\text{输出生成 (4.0×)}}\Big]$$

代入 `400 QPS`、$S_{\text{in}} = 8,192$、$S_{\text{out}} = 512$、$r_{\text{hit}} = 82\%$：
- **每请求加权等效 Token 数**：
  $$S_{\text{weighted}} = 8,192 \times 0.18 \times 1.0 + 8,192 \times 0.82 \times 0.20 + 512 \times 4.0 = 1,474.6 + 1,343.5 + 2,048.0 = \mathbf{4,866.1\text{ Weighted Tokens}}$$
- **每分钟归一化总吞吐 $\text{TPM}_{\text{norm}}$ 与所需 PTU 数**（按每 PTU 承载 `300,000 Weighted TPM` 计）：
  $$\text{TPM}_{\text{norm}} = 60 \times 400 \times 4,866.1 \approx \mathbf{99.9\text{M Weighted TPM}} \implies \text{PTUs} = \left\lceil \frac{99.9\text{M}}{0.3\text{M}} \right\rceil = \mathbf{333\text{ PTUs}}$$
  （若未做 Prompt 静态前缀置顶导致 $r_{\text{hit}} = 0\%$，则 $S_{\text{weighted}} = 8,192 + 2,048 = 10,240 \Rightarrow \mathbf{245.8\text{M TPM}} \Rightarrow$ 需购买 **`768–820 PTUs`**，白白多花 **`$3.76M` / 3年**！）

---

## Q3：企业五大核心 AI 业务场景的 `TTFT / TPOT / ITL / E2EL / Goodput` SLA 基准线是多少？

架构师在编写技术标书与网关路由规则时，必须针对以下 **五大业务场景** 制定差异化的 P50 / P90 / P99 SLA 门禁：

| 业务场景 | 典型输入 / 输出 ($S_{\text{in}} / S_{\text{out}}$) | `P90 / P99 TTFT` 红线 | `P90 / P99 ITL (TPOT)` 红线 | 端到端 `P99 E2EL` | 主导水位线瓶颈与推荐架构 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. 实时语音客服 / 数字人**<br/>（WebRTC Full-Duplex） | `1.5K In / 80 Out` | **`≤ 180 / 280 ms`**<br/>（超 300ms 产生对话冷场） | **`≤ 10 / 14 ms`**<br/>（`>70 tok/s`，防语音断续爆音） | `≤ 1.4 s` | **带宽水线 $N_{\text{bw}}$ 主导**：采用 `Thinker-Talker` 双脑分离 + `12.5Hz` 语音 Codec |
| **2. IDE 行内代码补全**<br/>（Coding FIM） | `2K In / 48 Out` | **`≤ 90 / 165 ms`**<br/>（超 250ms 被程序员敲键取消） | **`≤ 5 / 8 ms`**<br/>（`>125 tok/s` 瞬间弹出整行） | `≤ 0.55 s` | **延迟极度敏感**：`L40S / H200` 跑 `7B/14B FP8 + EAGLE-3/PLD` + `50ms` 客户端防抖 |
| **3. 企业知识库对话 RAG**<br/>（Employee Copilot） | `8K–16K In / 512 Out` | **`≤ 300 / 500 ms`** | **`≤ 14 / 18 ms`**<br/>（`55–70 tok/s`，超越人类阅读速） | `≤ 8.5 s` | **算力 $N_{\text{comp}}$ 与带宽 $N_{\text{bw}}$ 双重约束**：`PD 分离` + `Radix Prefix Cache` / `CacheBlend` |
| **4. 深度推理 / SWE Agent**<br/>（`<think>` CoT / 多步工具） | `16K–32K In / 4,096 Out` | `≤ 800 / 1,500 ms` | `≤ 15 / 22 ms`<br/>（靠高速吐词缩短 `4K` 思考等待） | **`35 – 65 s`** | **显存水线 $N_{\text{mem}}$ 爆炸**（Little's Law $B_{\text{active}}$ 放大 `6×`）：必须物理隔离独立慢池 + `MLA FP8` + `MTP` |
| **5. 离线文档抽取 / 评测批处理**<br/>（Nightly Batch / Judge） | `8K In / 1,024 Out` | 无强约束（分钟级队列） | 无单流约束，只看 **系统总 `TPS / $/1M`** | `< 4 小时`（夜间窗口） | **吞吐与成本主导**：前缀树全局排序分桶 + 复用日间在线池的**夜间潮汐空闲算力（`$0` 边际硬件成本）** |

---

## ✅ 生产落地核对清单（SA Production Readiness Checklist）

- [ ] **强制使用三道水位线公式定容**：立项评审表必须同时列出 $N_{\text{mem}}, N_{\text{bw}}, N_{\text{comp}}$ 三个数字及取最大值的依据，严禁只写“权重显存 ÷ 80GB”；
- [ ] **用 Little's Law 核算长尾并发 KV 显存**：对包含 `<think>` 推理模型或多轮 MCP 工具等待的业务，必须按真实 `P90 E2EL` 计算 $B_{\text{active}} = \text{QPS} \times \text{E2EL}$，并将慢思考请求物理隔离至独立 Decode 池；
- [ ] **云端 PTU 采购前先做静态前缀置顶工程**：将系统提示词、工具 Schema 与公共知识库固定在 Prompt 最前端，把 `r_hit` 拉升至 `80%+`，直接砍掉 `50%+` 的 PTU 预留账单；
- [ ] **以双 SLA `Goodput`（同时满足 `TTFT` 与 `ITL` 的有效请求占比 `≥ 99%`）作为唯一压测验收标准**。
