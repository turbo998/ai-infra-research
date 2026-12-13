# 企业级大模型部署模式全口径 TCO 拐点精算（`Serverless PAYGO` vs. `预留吞吐 PTU` vs. `自建 K8s/AKS + vLLM/SGLang`）与 `P80 基荷 + P20 削峰 + 夜间潮汐回填` 选型指南（`#936`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-paygo-ptu-k8s-tco-crossover-spillover-936-faq.en.md`)](enterprise-paygo-ptu-k8s-tco-crossover-spillover-936-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#551`)**: **[打开 PAYGO vs PTU vs 自建 K8s 双成本拐点与 P80/P20 削峰溢出交互 H5 沙盘](../h5/paygo-ptu-k8s-tco-crossover-spillover-936-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-paygo-ptu-k8s-tco-crossover-spillover-936-sizer.html](../reports/enterprise-paygo-ptu-k8s-tco-crossover-spillover-936-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-paygo-ptu-k8s-tco-crossover-spillover-936-cards.html](../reports/enterprise-paygo-ptu-k8s-tco-crossover-spillover-936-cards.html)**
> 🔗 **关联教程 (Related H5 Academy)**: [02 TPM/TPS 与 PTU 容量规划](../h5-academy/02-tpm-tps-capacity.html) · [成本拐点基础 (`#916`)](enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-faq.md)

![Enterprise PAYGO vs PTU vs Self-Hosted K8s TCO Crossover Summary](../../assets/svg/enterprise-paygo-ptu-k8s-tco-crossover-spillover-936-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟读懂三大采购模式）

企业在规划大模型平台预算时，CIO 与财务团队必问架构师一个灵魂问题：**“我们到底该直接调云厂商按 Token 计费的 `Serverless PAYGO API`，还是包年买公有云预留吞吐 `PTU`（Azure OpenAI PTU / 阿里云百炼 MU / AWS Bedrock GSU），还是自己买/租 GPU 搭 `K8s/AKS + vLLM/SGLang`？如果把 3 名全职 AI 基础设施 SRE 工程师 3 年 `$0.96M` 的人力成本和昼夜波峰波谷空转算进去，自建真的比云服务便宜吗？”**

本篇用包含 **硬件折旧、机房液冷电费、网络分摊与 `$0.96M/3年` 24×7 SRE 运维人力** 的全口径财务公式，为你锁定两大黄金切换拐点与削峰架构：

1. **全口径两大黄金成本拐点（`u = 26%` 与 `u = 58%`）**：
   - **拐点 ①（日均水位 `u < 26%` 或月均 `< 1.2B Tokens` ➔ 选 `Serverless PAYGO`）**：业务刚上线、流量脉冲极强且夜间归零时，买 PTU 或自建 GPU 会有 `74%+` 时间空转，按量付费 `PAYGO` 零固定沉没成本最划算；
   - **拐点 ②（日均水位 `26% ≤ u ≤ 58%` 或无专职 K8s GPU SRE 团队 ➔ 选 `预留 PTU 基荷 + PAYGO 溢出`）**：当全天平均水位跨过 **`26%`**，加上包年折扣与 `80%` Prefix Cache 的 `0.2×` 输入权重抵扣，**`PTU` 比纯 `PAYGO` 立省 `38%~52%`**，同时免除 `$0.96M` 自建 SRE 人力负担；
   - **拐点 ③（日均水位 `u > 58%` 且月均消耗 `> 4.6B Tokens` ➔ 选 `自建 K8s/AKS + vLLM/SGLang + 云端溢出`）**：只有当基荷足够大能够摊薄 `$0.96M` SRE 固定人力、且夜间能通过批处理/蒸馏回填把 24 小时综合利用率拉升至 **`> 85%`** 时，自建 K8s 才真正实现全口径成本腰斩（单百万词降至 **`$0.034 / 1M`**）！
2. **双峰脉冲流量的几何面积铁律：顶部 `62.5%` 的峰值高度，其实只占全月 `6.8%` 的 Token 面积！**
   - 典型企业办公流量在上午 `10:00` 与下午 `15:00` 冲上 **`600 QPS`** 尖峰，但全天均值仅 `142 QPS`（峰均比 **`4.2×`**）；
   - 如果傻傻按 `600 QPS` 最高点买齐 **`64× H200`（`$4.61M` 硬件 + `$0.96M` SRE = `$5.57M`）**，全天平均利用率只有可怜的 **`23.8%`**；
   - **首席架构师 `P80 + P20` 削峰公式**：只买 **`24× H200`（`$1.73M`）** 承接 `225 QPS` 以下的基荷（覆盖全月 **`93.2%`** 的 Token 总量！），当早晚高峰冲破 `85%` 水位时，由网关（`Azure APIM / Envoy GIE`）在 `0 ms` 内把顶部 **`6.8%`** 的尖峰流量无感溢出到公有云 **`Serverless PAYGO`（3 年仅花 `$0.25M`！）**，加上 `$0.30M` 精简托管运维，3 年全口径总 TCO 仅 **`$2.28M`**，比纯 PAYGO（`$6.48M`）**净省 `$4.20M (-64.8%)`**，比按峰值自建 64 卡（`$5.57M`）**净省 `$3.29M (-59.1%)`**！

| 评估维度（`600 QPS` 双峰脉冲 · 月均 `18.6B Tokens`） | ☁️ 方案 A：100% 公有云按量 `Serverless PAYGO` | 🎫 方案 B：按峰值 100% 买满预留 `PTU` / 自建 `64×H200` | ✅ 方案 C：`24×H200 P80 基荷` + `6.8% PAYGO 削峰` + `夜间潮汐回填` | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **常驻算力规模与覆盖流量** | `0` 预留（100% 走按量池） | `64× H200`（按 `600 QPS` 尖峰买满） | **`24× H200` 承载 `93.2%` Token 量 + `6.8%` 溢出 PAYGO** | **削减 `-62.5%` 常驻重资产** |
| **24 小时算力有效利用率** | N/A | `23.8%`（夜间与平峰 `76.2%` 算力白烧） | **`91.4%`（日间 `P80` 满载 + 夜间 `22:00–07:00` 离线批处理回填）** | **利用率跃升 `3.84×`** |
| **早高峰 `HTTP 429` 限流报错率** | `4.8%`（共享池突发配额触顶） | `0.0%` | **`0.0%`（网关 `85%` 队列水位毫秒级平滑溢出至云端）** | **100% 保障 SLA 连续性** |
| **全口径单百万 Token 成本** | `$0.323 / 1M` | `$0.277 / 1M`（含闲置与 SRE 摊销） | **`$0.034 / 1M`（含硬件、电费、溢出与运维全成本）** | **单 Token 成本下降 `9.5×`** |
| **3 年全口径总 TCO（含人力）** | **`$6.48M`** | **`$5.57M`**（`$4.61M` 卡 + `$0.96M` SRE） | **`$2.28M`**（`$1.73M` 卡 + `$0.25M` PAYGO + `$0.30M` 托管 SRE） | **净省 `$3.29M–$4.20M (-59%~-65%)`** |

---

## 💬 二、架构师灵魂拷问与步步手算（Soul-Searching Q&A & Step-by-Step Math）

### Q1：为什么很多企业自建 GPU 集群后算总账反而比买云端 `PTU` 更贵？那个隐形的“盈亏平衡门槛”怎么算？

1. **戳破“只拿显卡电费对比云 API 单价”的伪 FinOps 陷阱**：
   - 自建 `K8s + vLLM/SGLang` 生产集群有两大刚性成本黑洞：**① 固定人力成本 $C_{\text{SRE}}$**（至少需要 `2~3` 名熟悉 RDMA、DCGM、Kueue 与推理引擎排障的高级工程师轮班，3 年人力成本约 **`$0.96M`**）；**② 昼夜潮汐空转率 $(1 - u)$**（办公类应用夜间 10 小时几乎无流量，若无批处理回填，日均利用率 $u$ 仅 `22%~28%`）。
2. **三方全口径 3 年 TCO 精确方程**：
   - **纯 `Serverless PAYGO`**：$C_{\text{PAYGO}} = 36 \times V_{\text{month}} \times P_{\text{PAYGO}}$；
   - **纯 `预留 PTU`**：$C_{\text{PTU}}(u) = 36 \times N_{\text{PTU}}(\text{Peak}) \times P_{\text{PTU/mo}}$（单位有效 Token 成本随利用率 $u$ 成反比 $\propto 1/u$）；
   - **自建 `K8s GPU 集群`**：$C_{\text{K8s}}(u) = N_{\text{GPU}}(\text{Peak}) \times C_{\text{GPU,3yr}} + C_{\text{SRE}}(\$0.96\text{M})$。
   - **联立求解得两大黄金拐点**：
     - 当 **$u = 26\%$** 时，$C_{\text{PTU}} = C_{\text{PAYGO}}$（跨过 `26%` 利用率立即从 PAYGO 切向 PTU 基荷！）；
     - 当 **$u = 58\%$ 且月总 Token 量 $V_{\text{month}} > 4.6\text{B}$**（对应至少 **`≥ 16~24 张 H200`** 规模）时，节省的云溢价才足以覆盖 `$0.96M` SRE 工资，实现 $C_{\text{K8s}} < C_{\text{PTU}}$！

### Q2：为什么切掉顶部 `62.5%` 的 QPS 尖峰（从 `600 QPS` 切到 `225 QPS`），流出去的 Token 量却只占全月的 `6.8%`？

1. **峰值高度（Height）$\neq$ 流量面积（Area / Integral）**：
   - 流量曲线 $q(t)$ 下方的积分面积才是全月消耗的真实 Token 总量：$V_{\text{total}} = \int_0^T q(t)\,dt$；
   - 在一天 24 小时（`1,440` 分钟）里，`q(t) > 225 QPS` 的尖峰只出现在上午 `09:45–11:15` 和下午 `14:30–16:00` 合计约 **`180` 分钟** 内，且超出 `225 QPS` 的三角形尖顶平均超出高度仅为 `~140 QPS`；
   - 因此尖顶部分的面积占比为：
     $$\eta_{\text{spillover}} = \frac{\int_{q(t) > Q_{\text{base}}} \big(q(t) - Q_{\text{base}}\big)\,dt}{\int_0^T q(t)\,dt} \approx \mathbf{6.8\%}$$
2. **用 `6.8%` 的按量付费换取 `-62.5%` 的固定硬件削减**：
   - 如果为了吃下这 `6.8%` 的尖顶自己买卡，必须多买 $64 - 24 = \mathbf{40\text{ 张 H200}}$（花掉 **`$2.88M`**），而这 `40` 张卡在全天另外 `21` 个小时里 100% 空转；
   - 如果把这 `6.8%` 溢出给云端 `Serverless PAYGO`，3 年只需付 $6.48\text{M} \times 0.0385 = \mathbf{\$0.25\text{M}}$，**用 `$0.25M` 换回 `$2.88M` 硬件预算，净赚 `$2.63M`（投资回报率 `10.5×`）**！

---

## 🏗️ 三、P80 基荷 + P20 云端溢出 + 夜间潮汐回填全景架构图（Reference Architecture）

```mermaid
flowchart TB
    Traffic["企业全天双峰脉冲流量 (峰值 600 QPS · 均值 142 QPS)<br/>全月总吞吐 18.6B Tokens"] --> GW["统一 AI 网关 (Azure APIM / Higress + Envoy GIE)<br/>实时探测后端队列水位与 HBM KV 使用率"]

    GW -->|"① P80 主力基荷 (≤ 225 QPS · 占全月 93.2% Token 面积!)"| Base["自建 K8s / 预留 PTU 基荷池 (24× H200 · $1.73M)<br/>vLLM V1 / SGLang + 80% 前缀缓存 · 单价低至 $0.034/1M"]
    GW -.->|"② P20 削峰溢出 (当基荷 HBM > 85% 或 TTFT > 380ms · 仅占 6.8% 面积!)"| Burst["公有云 Serverless PAYGO 弹性池 (3 年仅 $0.25M)<br/>0 秒冷启动吸收 225~600 QPS 尖顶 · 0.0% HTTP 429 报错"]

    Night["③ 夜间潮汐回填队列 (22:00 - 07:00 零边际成本)<br/>离线文档清洗 (#822) · R1 蒸馏飞轮 (#907) · LLM-as-a-Judge (#814)"] -.->|"Kueue 低优可抢占作业填满夜间波谷"| Base
```

---

## ✅ 四、生产落地核对清单（Pre-Production Checklist）

- [ ] **未达 `16~24` 卡规模或无专职 K8s GPU SRE 团队前，严禁盲目自建裸金属 GPU 集群**：优先采用 `预留 PTU + PAYGO 溢出` 托管架构；
- [ ] **严禁按 `100%` 历史最高瞬时 QPS 采购 `PTU` 或常驻 GPU**：按 **`P75 ~ P80` 水位（约峰值 QPS 的 `35%~45%`）** 锁定基荷，即可覆盖 `92%+` 的全月 Token 量；
- [ ] **在网关配置双指标主动溢出策略（Active Spillover）**：不要等后端报 `HTTP 429` 才重试，而是当基荷池 `waiting_queue > 12` 或 `HBM_kv > 85%` 时直接将新请求无感路由至 `PAYGO`；
- [ ] **通过 `K8s Kueue Cohort` 将夜间 `22:00–07:00` 闲置的在线推理卡借给离线批处理、合成蒸馏与安全红队评测**，把 24 小时综合利用率推上 `90%+`。
