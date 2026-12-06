# 企业大模型云服务按量付费（`Serverless PAYGO`）vs. 预留吞吐（`PTU`）vs. 自建 K8s/AKS GPU 集群选型、TPM/TPS 换算与 3 年全口径 TCO 拐点算卡指南（#791）

> **Language / 语言**: **简体中文** | [English](./enterprise-cloud-paygo-vs-ptu-vs-self-hosted-k8s-tpm-tco-breakeven-sizer-faq.en.md) · [📱 打开交互式 H5 精读与 TPM/PTU/GPU 拐点沙盘](../h5/cloud-paygo-vs-ptu-vs-self-hosted-k8s-tpm-tco-breakeven-lab.html) · [🧮 打开独立交互计算器 (Sizer)](../reports/enterprise-cloud-paygo-vs-ptu-vs-self-hosted-k8s-tpm-tco-breakeven-sizer.html) · [🃏 查看 7-Card 4:5 评测报告](../reports/enterprise-cloud-paygo-vs-ptu-vs-self-hosted-k8s-tpm-tco-breakeven-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_cloud_paygo_vs_ptu_vs_self_hosted_k8s_tpm_tco_breakeven_sizer/README.md) · [返回总目录](../full-catalog-zh.md)

![企业大模型云服务 PAYGO vs PTU vs 自建 K8s GPU 全口径 TPM/TPS 换算与 3 年 TCO 拐点架构总览](../../assets/svg/enterprise-cloud-paygo-vs-ptu-vs-self-hosted-k8s-tpm-tco-breakeven-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速览）

| 评估维度 | 方案 A：纯按量付费 Serverless PAYGO (`$2.0/1M in, $8.0/1M out` · 50% 前缀缓存折扣) | 方案 B：按峰值 100% 购买预留吞吐 PTU (`180 PTUs` · 抗 `3.2×` 业务早高峰) | 方案 C：底座 P60 预留 PTU + 峰值自动溢出 PAYGO (`95 PTUs + AI Gateway 溢出`) | 方案 D：自建 K8s/AKS + `vLLM/SGLang` (`16× 预留 H200` + 计入 24×7 SRE 团队薪资) |
|---|---|---|---|---|
| **目标业务负载（可调基准）** | 月总吞吐 `6.0B Tokens/月`（日均 `70 QPS` · 早高峰 `224 QPS` · `PAR = 3.2×` · 输入 `4,000` / 输出 `500`） | 同左（`65%` 系统提示词/RAG 前缀命中率 · `P99 TTFT ≤ 300ms`） | 同左（`95 PTUs` 承载全天 `84.6%` 稳态流量，早高峰 `15.4%` 尖峰溢出至 PAYGO） | 月总吞吐 `15.0B–30.0B Tokens/月`（日均 `175–350 QPS` 持续高水位或主权合规） |
| **峰值 Input / Output TPM 与加权 PTU** | 峰值 `53.76M In TPM` + `6.72M Out TPM`（无预留 SLA，早高峰易触发 `HTTP 429` 限流） | 计入 `65%` 前缀缓存折减与输出 `4×` 权重后需 **`180 PTUs`**（非高峰闲置浪费 **`68.8%`**） | 底座仅购 **`95 PTUs`**（利用率高达 **`88.2%`**），超出部分由网关自动路由至 PAYGO | `16× H200`（`4P:12D` 分离 + `FP8`）可提供 **`112M 加权 TPM`** 物理吞吐上限 |
| **端到端延迟 SLA (`P99 TTFT` / `P99 ITL`)** | `920ms` / `28.5ms`（多租户共享池存在明显长尾抖动） | **`245ms`** / **`11.2ms`**（物理算力预留，延迟高度确定） | **`268ms`** / **`12.4ms`**（84.6% 请求走 PTU 极速通道，零 429 报错） | **`135ms`** / **`6.8ms`**（独占 `H200 NVLink` + `SGLang RadixCache`） |
| **3 年全口径人力与运维隐性成本** | **$0**（零运维，开箱即用） | **$0**（云厂商全托管 SLA） | **$0**（仅需网关配置主备路由规则） | **`$144.0万 / 3 年`**（需至少 `2–3` 名全职 K8s/GPU/vLLM SRE 轮班值守，`$48万/年`） |
| **在 `6.0B Tokens/月` 下的 3 年总 TCO** | **`$302.4万 / 3 年`**（折合 `$0.0140 / 1K` 混合 Token） | **`$388.8万 / 3 年`**（因按 `3.2×` 峰值买满 PTU 导致夜间大量空转） | **`$198.2万 / 3 年`**（**中等规模最优解：比纯 PTU 省 `-49.0%`，比纯 PAYGO 省 `-34.5%`**） | **`$270.0万 / 3 年`**（其中 GPU 硬件/租赁仅 `$126.0万`，但 SRE 人力占 `$144.0万`） |
| **在 `15.0B Tokens/月` 下的 3 年总 TCO** | **`$756.0万 / 3 年`**（按量账单随业务量线性失控） | **`$864.0万 / 3 年`**（`400 PTUs` 全买） | **`$462.5万 / 3 年`**（`220 PTUs` + 溢出 PAYGO） | **`$270.0万 / 3 年`（大规模最优解：比纯 PAYGO 省 `$486.0万 / -64.3%`，比混合 PTU 省 `$192.5万`）** |
| **架构师三大精准拐点红线** | **拐点 ①（`< 1.2B Tokens/月` 或日均 `< 14 QPS`）**：闭眼选 **纯 Serverless PAYGO + Prompt Caching** | **绝对禁止按业务 `100%` 峰值买满 PTU**（昼夜峰谷比 `PAR > 2.0×` 时必亏） | **拐点 ②（`1.2B – 8.5B Tokens/月`）**：黄金法则是 **`P60 底座 PTU + 峰值溢出 PAYGO`** | **拐点 ③（`> 8.5B Tokens/月` 或强数据不出域）**：跨过 **`$144万` SRE 人力摊薄线**，果断上 **自建 K8s GPU** |

---

## 2. 灵魂拷问 Q&A：为什么 80% 的企业算错了 PTU 数量，或者在低流量下盲目买卡自建亏掉上百万？（Real-World Pain Points）

### Q1：业务方只给了“日活请求数”或“峰值 QPS”，架构师如何精确手算 Input TPM、Output TPM、云端 PTU 数量以及自建 GPU 卡数？
在企业容量评审会上，最大的鸡同鸭讲是：**应用团队讲 `QPS`（每秒请求数），云厂商账单和限流讲 `TPM`（每分钟 Token 数）与 `PTU`（预留吞吐单元），而基础设施团队讲 `GPU 卡数` 与 `TPS`（每秒生成 Token 数）**。架构师必须掌握以下**四步标准换算公式**：

1. **第一步：从并发请求 `QPS` 换算原始 `Input TPM` 与 `Output TPM`**：
   设稳态平均请求率为 $Q_{\text{avg}}$（req/s），早高峰峰谷比为 $\text{PAR} = Q_{\text{peak}} / Q_{\text{avg}}$（典型企业办公助手 $\text{PAR} \approx 3.0\times\text{–}3.5\times$），单次请求平均输入长度为 $L_{\text{in}}$，平均输出长度为 $L_{\text{out}}$：
   $$\text{TPM}_{\text{in, peak}} = 60 \times Q_{\text{peak}} \times L_{\text{in}}, \qquad \text{TPM}_{\text{out, peak}} = 60 \times Q_{\text{peak}} \times L_{\text{out}}$$
   - **手算算例**：日均 $Q_{\text{avg}} = 70\text{ QPS}$，早高峰 $Q_{\text{peak}} = 224\text{ QPS}$（$\text{PAR} = 3.2\times$），$L_{\text{in}} = 4,000$，$L_{\text{out}} = 500$：
     - 原始峰值输入：$\text{TPM}_{\text{in, peak}} = 60 \times 224 \times 4,000 = \mathbf{53,760,000\text{ TPM}}$（`53.76M TPM`）；
     - 原始峰值输出：$\text{TPM}_{\text{out, peak}} = 60 \times 224 \times 500 = \mathbf{6,720,000\text{ TPM}}$（`6.72M TPM`）；
     - 月度总 Token 量（按每月 `30` 天、全天有效折算时长相当于日均流量的 `86,400` 秒计）：
       $$V_{\text{month}} = 30 \times 86,400 \times 70 \times (4,000 + 500) \approx \mathbf{8.16\text{B 满载}} \quad (\text{计入周末休市折减 } 0.735 \implies \mathbf{6.0\text{B Tokens/月}})$$

2. **第二步：计入前缀缓存（`Prompt Caching`）与输出权重（`Output Weight`）换算云端 `PTU`**：
   - 在 Azure OpenAI / Microsoft Foundry 等主流云平台中，由于 Decode 生成（访存受限）比 Prefill 消耗更多 GPU 时间片，**`1` 个 Output Token 通常折算为 $w_{\text{out}} = 3\text{–}4$ 个 Input Token 的 PTU 额度**；同时，命中自动前缀缓存（`Prompt Caching`，命中率记为 $h_{\text{cache}}$）的输入 Token 享受 **$d_{\text{cache}} = 50\%\text{–}75\%$ 的吞吐额度与计费扣减**：
   $$\text{TPM}_{\text{weighted, peak}} = \text{TPM}_{\text{in, peak}} \cdot (1 - d_{\text{cache}} \cdot h_{\text{cache}}) + w_{\text{out}} \cdot \text{TPM}_{\text{out, peak}}$$
   $$\text{PTU}_{\text{required}} = \left\lceil \frac{\text{TPM}_{\text{weighted, peak}}}{\text{TPM}_{\text{per\_PTU}}} \right\rceil$$
   - **手算算例**：取 $h_{\text{cache}} = 65\%$，$d_{\text{cache}} = 50\%$（有效输入折扣因子 $1 - 0.325 = 0.675$），输出权重 $w_{\text{out}} = 4.0$，单 PTU 标称承载 $\text{TPM}_{\text{per\_PTU}} = 350,000$ 加权 TPM（单价约 `$600/PTU/月` 年付保底）：
     $$\text{TPM}_{\text{weighted, peak}} = 53.76\text{M} \times 0.675 + 4 \times 6.72\text{M} = 36.29\text{M} + 26.88\text{M} = \mathbf{63.17\text{M 加权 TPM}}$$
     - 若按 `100%` 峰值傻买 PTU：$\text{PTU}_{\text{100\% peak}} = \lceil 63.17\text{M} / 0.35\text{M} \rceil = \mathbf{180\text{ PTUs}}$（3 年成本 $180 \times \$600 \times 36 = \mathbf{\$388.8\text{万}}$！但夜间与平峰期平均仅用 `56 PTUs`，**高达 `68.8%` 的预留算力白白空转**）。
     - 若按 **`P60` 稳态水位（覆盖全天 `84.6%` Token 流量）配置底座 PTU**：仅需购置 **`95 PTUs`**（3 年成本 `$205.2万`；在计入阶梯协议折扣后仅 `$151.4万`），早高峰超出 `95 PTUs` 的 `15.4%` 尖峰请求由企业 AI Gateway 自动捕获 `HTTP 429` 或基于令牌桶水位**零感溢出至 Serverless PAYGO**（3 年溢出账单仅 `$46.8万`），合计 3 年总成本骤降至 **`$198.2万`（立省 `$190.6万 / -49.0%`）**！

### Q2：为什么很多企业算出来的“自建 GPU 比云 API 便宜 70%”上线后却变成了巨额亏损？
因为 **90% 的内部 PPT 只拿“裸金属 GPU 租金”去对比“云 API 账单”，故意漏算了两大决定生死的分母**：
1. **第一座大山：24×7 AI 基础设施 SRE 工程团队薪资（`$48万/年` = `$144.0万 / 3 年`）**：
   - 一旦从托管云 API 切换到自建 K8s/AKS + `vLLM/SGLang` 集群，企业必须自行承担：驱动/CUDA/NCCL 升级、网卡 PFC/RoCE 排障、节点 Xid 掉卡自动隔离、模型权重灰度发布、网关限流与 Prometheus/DCGM 告警值守。即便只配置 `2.5` 名资深 AI Infra 工程师（含海外/一线城市全包人力成本约 `$19.2万/人/年`），3 年固定人力底噪就是 **`$144.0万`**！
2. **第二座大山：昼夜峰谷比（`PAR = 3.2×`）导致的 GPU 真实有效利用率不足 `31%`**：
   - 理论压测时，一张 H200 可以跑满 `100%` 吞吐；但在真实企业生产中，为了保证早高峰 10:00 的 `P99 TTFT ≤ 300ms`，你的 GPU 必须按高峰并发配置，而在凌晨 00:00–07:00 和周末几乎没有流量。
3. **算清全口径账本后的“成本倒挂区（Cost Inversion Zone）”**：
   - 在月吞吐 **`< 8.5B Tokens/月`** 时，自建 K8s 集群虽然硬件仅需 `16× H200`（3 年预留租赁 `$126.0万`），但加上 **`$144.0万` SRE 人力成本**后总 TCO 达 **`$270.0万`**，反而比 **`P60 PTU + PAYGO 溢出`（`$198.2万`）贵出 `$71.8万`**！
   - 只有当全集团月吞吐跨过 **`8.5B Tokens/月`**（例如达到 `15.0B–30.0B Tokens/月`），`16× H200` 集群被高密度多租户流量充分填满（且夜间闲置算力可通过 Kueue 潮汐调度拿去跑批量数据处理与 GRPO 微调），自建 K8s 的 3 年总成本仍稳定在 **`$270.0万`**，而纯 PAYGO 飙升至 **`$756.0万`**、混合 PTU 升至 **`$462.5万`**——此时自建 K8s 才真正实现 **`-64.3%` 的压倒性成本优势**！

---

## 3. 端到端混合云流量削峰与三级算力路由参考架构（Reference Architecture）

```mermaid
flowchart TD
    subgraph Traffic["1. 企业多业务线全天候脉冲流量 (PAR = 3.2x · 65% 共享前缀)"]
        A["早高峰脉冲 (09:30-11:30: 224 QPS)<br/>平峰办公 (14:00-18:00: 110 QPS)<br/>夜间批处理/评测 (22:00-07:00)"]
    end

    subgraph Gateway["2. 企业统一 AI Gateway (Envoy / Azure APIM · 令牌桶水位 + 前缀亲和)"]
        B["双门禁语义缓存 (拦截 28.5% 重复 FAQ)<br/>+ 一致性哈希会话亲和 (最大化 65% Prompt Cache 命中)"]
        C{"实时加权 TPM 水位监控<br/>当前负载 ≤ 底座预留阈值?"}
        B --> C
    end

    subgraph Tier1["3A. 稳态主力底座 (承接 84.6% 流量 · 确定性低延迟)"]
        D1["中规模阶段 (1.2B - 8.5B Tok/月):<br/>云端 P60 预留吞吐 (95 PTUs · 88.2% 利用率 · P99 TTFT 245ms)"]
        D2["大规模/主权阶段 (> 8.5B Tok/月):<br/>自建 K8s/AKS 16x H200 (4P:12D PD分离 · P99 TTFT 135ms)"]
    end

    subgraph Tier2["3B. 弹性削峰溢出池 (承接 15.4% 早高峰尖峰 · 按实际 Token 付费)"]
        E["多区域 Serverless PAYGO 弹性池<br/>(触发 85% PTU 水位或 HTTP 429 在 <2ms 内无感切换)"]
    end

    subgraph Tier3["3C. 夜间潮汐与异步批处理池 (21:00 - 07:00 填谷)"]
        F["云端 Batch API (50% 折扣)<br/>或 自建 K8s Kueue 夜间空闲 GPU 潮汐回收 (跑离线评测/蒸馏)"]
    end

    A --> B
    C -- "≤ P60 水位 (84.6% 流量)" --> D1
    C -- "自建大规模底座" --> D2
    C -- "> P60 尖峰溢出 (15.4% 流量)" --> E
    A -. "T+1 非实时批量任务" .-> F

    style Gateway fill:#eff6ff,stroke:#2563eb,stroke-width:2px
    style Tier1 fill:#ecfdf5,stroke:#059669,stroke-width:2px
    style Tier2 fill:#fffbeb,stroke:#d97706,stroke-width:2px
```

---

## 4. 四大部署模式全口径 TCO 横向选型决策矩阵（Decision Matrix across Scale Tiers）

*基准参数：输入长度 $L_{\text{in}}=4,000$，输出长度 $L_{\text{out}}=500$，前缀缓存命中率 $h_{\text{cache}}=65\%$（享受 $50\%$ 输入折扣），早高峰峰谷比 $\text{PAR}=3.2\times$，自建包含 `$144.0万 / 3年` 全职 SRE 团队成本与 `16× H200`（`$2.98/GPU/hr` 3 年预留全包价 = `$126.0万`）。*

| 企业月均 Token 规模 (Monthly Volume) | 对应日均 / 峰值 QPS | 方案 A：纯按量 PAYGO (3 年 TCO) | 方案 B：100% 峰值买满 PTU (3 年 TCO) | 方案 C：P60 底座 PTU + PAYGO 溢出 (3 年 TCO) | 方案 D：自建 K8s GPU + 24×7 SRE (3 年 TCO) | 架构师唯一推荐方案 (Winner) |
|---|---|---|---|---|---|---|
| **起步探索期 (`0.5B Tokens/月`)** | `5.8 QPS` / `18.5 QPS` | **`$25.2万` ✅** | `$34.6万` (`16 PTUs`) | `$21.8万` (省额不足抵消复杂度) | `$175.5万` (4卡+SRE严重倒挂 ❌) | **方案 A：纯 Serverless PAYGO + Prompt Cache** |
| **部门规模期 (`2.5B Tokens/月`)** | `29 QPS` / `93 QPS` | `$126.0万` | `$162.0万` (`75 PTUs`) | **`$82.6万` ✅ (40 PTUs+溢出)** | `$207.0万` (8卡+SRE仍倒挂 ❌) | **方案 C：P60 PTU (`40 PTUs`) + PAYGO 溢出** |
| **中型企业期 (`6.0B Tokens/月`)** | `70 QPS` / `224 QPS` | `$302.4万` | `$388.8万` (`180 PTUs`) | **`$198.2万` ✅ (95 PTUs+溢出)** | `$270.0万` (16×H200+SRE) | **方案 C：P60 PTU (`95 PTUs`) + PAYGO 溢出** |
| **集团盈亏平衡点 (`8.5B Tokens/月`)** | `99 QPS` / `317 QPS` | `$428.4万` | `$550.8万` (`255 PTUs`) | **`$272.0万` ⚖️** | **`$270.0万` ⚖️ (首次追平!)** | **8.5B 拐点：开始从 PTU 迁往自建 K8s 主力池** |
| **大型智算中心 (`15.0B Tokens/月`)** | `175 QPS` / `560 QPS` | `$756.0万` ❌ | `$864.0万` (`400 PTUs`) ❌ | `$462.5万` (`220 PTUs`+溢出) | **`$270.0万` ✅ (`16× H200` 满载)** | **方案 D：自建 K8s `16× H200` + 云端 PAYGO 灾备** |
| **超大规模工厂 (`30.0B Tokens/月`)** | `350 QPS` / `1,120 QPS` | `$1,512.0万` ❌ | `$1,728.0万` (`800 PTUs`) ❌ | `$918.0万` (`440 PTUs`+溢出) | **`$396.0万` ✅ (`32× H200` + SRE)** | **方案 D：自建 K8s `32× H200` (单价 `$0.0037/1K`，省 `-73.8%`)** |

---

## 5. 生产落地核对清单（Pre-Production Solution Architect Checklist）

- [ ] **1. 严禁按 `100%` 早高峰峰值采购 PTU**：调取过去 30 天每 5 分钟粒度的真实 TPM 监控曲线，画出累积分布函数（CDF），将 **PTU 保底水位锁定在 `P55–P65` 分位点（覆盖 `80%–86%` 的全天总 Token）**，其余早高峰尖峰必须通过 AI Gateway 自动溢出至按量 PAYGO。
- [ ] **2. 强制配置前缀亲和路由以吃满 `50%–75%` Prompt Caching 折扣**：无论是使用云端 PTU/PAYGO 还是自建 `vLLM/SGLang`，网关层不得使用盲目轮询（Round-Robin）将同一多轮会话或同一知识库请求打散到不同后端实例/区域，必须按 `tenant_id + system_prompt_hash` 做一致性哈希亲和。
- [ ] **3. 将可延迟 `T+1` 的离线任务全部剥离出实时 PTU/GPU 池**：文档批量摘要、全量评测、离线合成数据生成严禁在白天占用昂贵的实时 PTU 额度；云上统一走 **Batch API（直降 `50%`）**，自建集群通过 **K8s Kueue 夜间潮汐队列（`21:00–07:00`）** 零成本复用白天在线推理卡。
- [ ] **4. 立项自建 GPU 集群前必须通过“`8.5B Tokens/月` + SRE 人力全成本”双重门禁**：若业务月均 Token 低于 `8.5B` 且无强制离线物理隔离合规要求，优先采用 **`P60 PTU + PAYGO 溢出`**，避免被每年 `$48万+` 的 24×7 底软运维人力拖入负 ROI 泥潭。
