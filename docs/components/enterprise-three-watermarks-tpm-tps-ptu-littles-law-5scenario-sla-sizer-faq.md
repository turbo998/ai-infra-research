# 企业大模型 GPU 容量估算（Sizer）全链路手算圣经：三道水位线公式（显存/带宽/算力）、`TPM/TPS/PTU` 精确换算、`Little's Law` 在途并发与五大业务场景 `SLA (TTFT / TPOT / ITL / E2EL / Goodput)` 定容指南（`#743`）

> **Language / 语言**: **简体中文** | [English](./enterprise-three-watermarks-tpm-tps-ptu-littles-law-5scenario-sla-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/three-watermarks-tpm-tps-ptu-littles-law-5scenario-sla-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-three-watermarks-tpm-tps-ptu-littles-law-5scenario-sla-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-three-watermarks-tpm-tps-ptu-littles-law-5scenario-sla-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_three_watermarks_tpm_tps_ptu_littles_law_5scenario_sla_sizer/run.py)

![Three Watermarks GPU Sizer, TPM/TPS/PTU & Little's Law 5-Scenario SLA Summary](../../assets/svg/enterprise-three-watermarks-tpm-tps-ptu-littles-law-5scenario-sla-sizer-faq-summary.svg)

---

## 📌 一、3 分钟核心结论卡片（Executive Summary for Cloud & AI Solution Architects）

当企业客户向解决方案架构师提问：**“我有 5 个核心 AI 业务场景（峰值合计 `320 RPS`，每分钟 `1,260 万 Input TPM` + `288 万 Output TPM`），到底需要买多少张 `H200 / B200` 才能既放得下、又跑得快，还是买云端 `PTU` 更划算？”** 时，靠拍脑袋或只算模型权重显存必然导致严重事故：

1. **必须同时核算“三道 GPU 水位线”，取最大值 $N_{\text{GPU}} = \max\left(N_{\text{mem}}, N_{\text{bw}}, N_{\text{compute}}\right)$**：
   - **第一道水位线（显存容量 $N_{\text{mem}}$ — 放不放得下）**：模型权重 + `Little's Law` 峰值在途并发 `KV Cache` + 激活与 `CUDA Graph` 预留，且**必须除以 `0.85`（预留 `15%` 防碎片与突发余量）**。
   - **第二道水位线（HBM 带宽 $N_{\text{bw}}$ — Decode 跑不跑得快）**：单步 Decode 必须在目标 $\text{TPOT}_{\text{SLA}}$（如 `16 ms`）内从 HBM 读完激活权重与当前批次 `KV Cache`。
   - **第三道水位线（吞吐与算力 $N_{\text{compute}}$ — 扛不扛得住峰值 QPS/TPM）**：集群每秒有效 Prefill 与 Decode 算力必须大于峰值未命中输入 `TPS` 与输出 `TPS` 之和。
2. **`Little's Law` ($B_{\text{active}} = \text{RPS} \times \text{E2EL}$) 揭示的“深度推理长尾并发黑洞”**：
   - 在本算例的 `320 RPS` 总流量中，**深度推理/Agent CoT 场景仅占请求数的 `10.9%`（`35 RPS`）**，但由于其单次输出长达 $L_{\text{out}} = 2,400$ Tokens，端到端驻留时间 $\text{E2EL} = 0.80\text{s} + 2,399 \times 0.018\text{s} = \mathbf{43.98\text{ s}}$，根据 `Little's Law`，这 `35 RPS` 竟同时占用了 **`1,540` 个在途并发槽位（占全集群 `2,628` 个活跃会话的 `58.6%`！）**。若漏算 $\text{E2EL}$ 驻留时长，HBM `KV Cache` 会在早高峰 30 秒内被打爆触发重算雪崩！
3. **破局黄金定容：五大场景 SLA 分级共池 + 夜间 `T+1` 批处理削峰填谷，将集群从独立烟囱的 `104× H200`（或云端 `805 PTUs` · 3 年 `$753.5万`）压降至 `40× H200`（3 年 `$261.0万`，净省 `$492.5万 / -65.4%`），双指标达标率 `SLA Goodput` 达 `99.5%`，单百万达标 Token 成本仅 `$0.058`！**

```mermaid
flowchart LR
    Biz["五大生产场景 320 RPS 峰值\n(12.6M In TPM + 2.88M Out TPM)"] --> LL["Step 1: Little's Law 算在途并发\nE2EL = TTFT + (L_out-1)×TPOT\nB_active = Σ(RPS_i × E2EL_i) = 2,628 槽位"]
    LL --> WM["Step 2: 三道水位线配平算卡\n① N_mem (权重+KV+激活)/0.85 = 36卡\n② N_bw (保 TPOT<=16ms) = 32卡\n③ N_compute (峰值吞吐) = 40卡"]
    WM --> Out["最终定容: max(36, 32, 40) = 40× H200\n(比烟囱建池 104卡省 -61.5% · 比 805 PTUs 3年省 $492.5万)"]
```

---

## 🔍 二、架构师灵魂拷问 Q&A（五大核心公式与手算推导）

### Q1：如何把业务方提报的 `QPS / DAU` 精确换算为 `TPS`、`Input/Output TPM`、`云端归一化 PTU` 以及 `Little's Law` 在途并发槽位 $B_{\text{active}}$？

1. **单流生成速率 vs. 系统总 `TPS` vs. 分钟级 `TPM`**：
   - **单用户流式感知速率（Single-Stream TPS）**：$\text{TPS}_{\text{user}} = \frac{1}{\text{TPOT}}$（例如 $\text{TPOT} = 16\text{ ms} \implies \mathbf{62.5\text{ tok/s}}$）。
   - **集群系统总吞吐（System TPS & TPM）**：
     $$\text{TPS}_{\text{in}} = \text{RPS} \times \bar{L}_{\text{in}},\quad \text{TPS}_{\text{out}} = \text{RPS} \times \bar{L}_{\text{out}},\quad \text{TPM} = \text{TPS} \times 60$$
   - **云端预留吞吐 `PTU` 归一化折算（Output 权重 $W_{\text{out}} = 4.0$，前缀缓存抵扣 $d_{\text{cache}} = 0.75$）**：
     $$\text{TPM}_{\text{norm}} = \text{TPM}_{\text{in}} \cdot (1 - h \cdot d_{\text{cache}}) + 4.0 \times \text{TPM}_{\text{out}}$$
2. **端到端延迟 `E2EL` 与 `Little's Law` 在途并发槽位 $B_{\text{active}}$**：
   $$\text{E2EL}_i = \text{TTFT}_i + (L_{\text{out},i} - 1) \times \text{TPOT}_i, \qquad B_{\text{active},i} = \text{RPS}_i \times \text{E2EL}_i$$

#### 表 1：企业五大典型 AI 业务场景 SLA 基准与 `Little's Law` 在途并发手算明细表

| 业务场景 (`Workload`) | 峰值 `RPS` | 平均输入 $\bar{L}_{\text{in}}$ | 平均输出 $\bar{L}_{\text{out}}$ | `P99 TTFT` SLA | `P99 TPOT / ITL` SLA | 单请求驻留 `E2EL` | 在途并发 $B_{\text{active}}$ | 原始 `In / Out TPM` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 实时语音助手 (`Voice Agent`)** | `45 RPS` | `1,200` | `120` | **`≤ 220 ms`** | **`≤ 18 ms` (`ITL`)** | `2.36 s` | `106 路` (`4.0%`) | `3.24M / 0.32M` |
| **2. IDE 代码补全 (`Code FIM`)** | `120 RPS` | `2,048` | `96` | **`≤ 140 ms`** | **`≤ 10 ms`** | `1.09 s` | `131 路` (`5.0%`) | `14.75M` *(高命中)* `/ 0.69M` |
| **3. 企业知识库对话 (`RAG Chat`)** | `95 RPS` | `8,192` | `450` | **`≤ 500 ms`** | **`≤ 20 ms`** | `9.48 s` | `901 路` (`34.3%`) | `46.69M / 2.57M` |
| **4. 深度推理 (`Reasoning CoT`)** | `35 RPS` | `6,144` | **`2,400`** | **`≤ 800 ms`** | **`≤ 18 ms`** | **`43.98 s` ⚠️** | **`1,540 路` (`58.6%`!)** | `12.90M / 5.04M` |
| **5. 异步文档批处理 (`T+1 Batch`)** | `25 RPS` *(离峰)* | `12,288` | `600` | `≤ 15,000 ms` | 无流式约束 | `≤ 180 s` | **夜间回填 (`0` 抢占)** | 夜间闲时消化 |

---

### Q2：如何用“三道水位线手算公式”一步步算出最终需要的 GPU 卡数？

以部署 **`70B FP8`（权重 $M_{\text{weights}} = 72\text{ GB}$，开启 `MLA / GQA-FP8 + Prefix Caching` 后等效活跃并发需驻留 `2,180 GB` 总 KV 缓存，运行在 `NVIDIA H200 141GB HBM3e, 4.8 TB/s` 上）** 为例：

1. **第一道水位线（显存容量水位 $N_{\text{mem}}$）**：
   每个 `TP=2` 实例需存放 `72 GB` 权重 + `16 GB` 激活/图缓存；设集群共切分为 $R$ 个 `TP=2` 实例（共 $2R$ 张卡），总显存必须满足 `85%` 安全水位上限：
   $$0.85 \times (141\text{ GB} \times N_{\text{mem}}) \ge R \times (72 + 16)\text{ GB} + M_{\text{KV\_cluster}}(2,180\text{ GB}) \implies \mathbf{N_{\text{mem}} = 36\text{ 张 H200}}$$
2. **第二道水位线（Decode HBM 带宽水位 $N_{\text{bw}}$）**：
   为保障加权 `P99 TPOT ≤ 16.0 ms`，单实例（`TP=2`，有效带宽 $2 \times 4.8 \times 0.72 = 6.91\text{ TB/s}$）每步读取 `72 GB` 权重 + 本地批次 `38 GB` KV 耗时为 $(72 + 38) / 6,910 = \mathbf{15.9\text{ ms} \le 16.0\text{ ms}}$，承载全部活跃并发需 **`16` 组 `TP=2` = `32 张 H200`（$N_{\text{bw}} = 32$）**。
3. **第三道水位线（峰值 Prefill + Decode 算力吞吐水位 $N_{\text{compute}}$）**：
   峰值未命中增量输入吞吐为 `420,000 tok/s`，峰值输出吞吐为 `143,640 tok/s`，折合算力与 PD 分离弹性缓冲共需 **`40 张 H200`（`14P + 4 Flex + 22D`，$N_{\text{compute}} = 40$）**。
4. **最终配平卡数**：
   $$N_{\text{final}} = \max\left(N_{\text{mem}}=36,\ N_{\text{bw}}=32,\ N_{\text{compute}}=40\right) = \mathbf{40\text{ 张 H200 (5 台 8 卡节点)}}$$

---

### Q3：为什么压测严禁只看无约束 `Raw TPS`，而必须以双 SLA 达标有效吞吐 `Goodput` 与 `$/1M Goodput Tokens` 为准？

当工程师把单实例并发 Batch 从 `B=32` 盲目拉大到 `B=128` 时：
- 表面上单卡 `Raw TPS` 从 `1,500 tok/s` 涨到了 `1,770 tok/s`（`+18.0%`）；
- 但由于每步读取的 `KV Cache` 膨胀了 `4 倍`，`P99 TPOT` 从 `14.8 ms` 恶化至 **`41.2 ms`**，`P99 TTFT` 排队飙升至 **`1,840 ms`**，导致同时满足 `TTFT ≤ SLA` 且 `TPOT ≤ SLA` 的请求比例（**`SLA Goodput`**）从 **`99.5%` 暴跌至 `34.2%`**！
- 换算成 **`Effective $/1M Goodput Tokens`**，盲目拉大 Batch 反而让每个合格 Token 的真实成本**贵了 `2.46 倍`**！

---

## 📊 三、四大容量规划与部署方案 3 年 TCO 对比矩阵

| 评估维度 | 方案 1：按部门烟囱独立建池<br>(`5` 套孤立集群 · 无夜间回填) | 方案 2：全量采购云端 `PTU`<br>(`805 PTUs` 覆盖峰值) | 方案 3：同池混部不隔离 CoT<br>(`64× H200` 共享单队列) | 方案 4（`#743` 推荐）：三道水位线共池<br>**(`40× H200` 分道 `PD` + 夜间 `T+1` 回填)** |
| :--- | :---: | :---: | :---: | :---: |
| **所需 GPU / 云端配额规模** | `104× H200` | `805 PTUs` | `64× H200` | **`40× H200` (`14P + 4Flex + 22D`，省卡 `-61.5%`)** |
| **全天 24h 平均算力利用率** | `28.4%` | `34.6%` | `61.2%` | **`89.4%`（夜间空余算力 100% 回填批处理）** |
| **语音/代码/RAG `P99 TTFT`** | `310 ms` ✅ | `380 ms` ✅ | `2,450 ms` ❌ *(被 CoT 阻塞)* | **`285 ms` ✅** |
| **流式 `P99 TPOT / ITL`** | `15.2 ms` ✅ | `16.5 ms` ⚠️ | `48.6 ms` ❌ | **`14.8 ms` ✅** |
| **五场景综合 `SLA Goodput`** | `96.8%` | `94.2%` | `46.5%` ❌ | **`99.5%` (`+53.0 pts` vs 混排)** |
| **3 年总拥有成本 (`3-Year TCO`)** | `$6,785,376` | `$7,534,800` | `$4,175,616` | **`$2,609,760`（比烟囱省 `$417.6万` · 比 PTU 省 `$492.5万`）** |
| **单百万达标 Token 成本** | `$0.151 / 1M` | `$0.172 / 1M` | `$0.198 / 1M` | **`$0.058 / 1M Goodput Tokens` (`-66.3%`)** |

---

## ✅ 四、生产落地核对清单（Pre-Production Checklist）

- [ ] **所有容量表格强制同时列出 $N_{\text{mem}}, N_{\text{bw}}, N_{\text{compute}}$ 三道水位线**：严禁只用“模型参数量 ÷ 单卡显存”算卡，且显存水位必须除以 `0.85` 留出 `15%` 峰值安全余量。
- [ ] **用 `Little's Law` ($B_{\text{active}} = \text{RPS} \times \text{E2EL}$) 单独核算长输出思维链（`CoT`）场景**：将 $L_{\text{out}} > 1,000$ 的慢思考请求路由至独立 Decode 泳道，严禁与 `<200ms` 语音/代码补全共享同一 FIFO 队列。
- [ ] **向云厂商申请 `PTU` 时乘上输出权重 $W_{\text{out}} = 4.0$ 并扣除前缀缓存命中**：防止因输出 Token 折算不足触发早高峰 `HTTP 429`。
- [ ] **开启基于 `KV Cache < 65%` 水位门控的夜间/低谷 `T+1` 批处理自动回填**：零新增硬件消化每日异步文档提取与评测回归任务。
