# Hyperbolic.ai（Hyperbolic Labs）深度商业、技术架构与前景研报：它在做什么、营收质量如何、未来前途怎样？

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`hyperbolic-ai-compute-liquidity-forge-economics-outlook-faq.en.md`)](hyperbolic-ai-compute-liquidity-forge-economics-outlook-faq.en.md)**
> 📊 **交互式 H5 商业与算力流动性沙盘 (Interactive H5 Study Lab)**: **[打开 Hyperbolic.ai 架构演进、营收拆解与竞品雷达 H5](../h5/hyperbolic-ai-compute-liquidity-economics-lab.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [PAYGO vs PTU vs 自建 TCO 选型](cloud-llm-deployment-paygo-ptu-self-hosted-aks-kaito-tco-selection-faq.md) · [GPU 硬件 SKU TCO 对比](ai-gpu-hardware-sku-h100-h200-b200-gb200-mi325x-tco-selection-faq.md) · [GPU 可观测与 FinOps 治理](enterprise-gpu-observability-dcgm-otel-genai-finops-governance-selection-faq.md) · [InfiniBand vs. RoCEv2 网络选型](ib-vs-ethernet-roce-selection-faq.md)

---

## 📌 核心结论速览（Executive Summary）

**截至 2026 年 12 月，Hyperbolic.ai（Hyperbolic Labs）已经完成了一次非常关键的战略跃迁：从 2024 年主打 Web3/DePIN 的“去中心化 GPU 网络”，成功转型为轻资产的“多云异构 GPU 编排控制面 + 算力流动性交易平台（Compute Liquidity & Orchestration Platform）”**，核心定位可一句话概括为：**不自己背债建机房，专门帮全球 300+ 碎片化 Neocloud 卖掉闲置算力，同时帮 AI 团队/Agent 以更低成本跨云调卡与套期保值。**

| 维度 | 核心事实（截至 2026 年 Q4 公开核验数据） | 解决方案架构师（SA）与投资人视角判读 |
| :--- | :--- | :--- |
| **定位与主营业务** | 4 大产品线：**按需/预留 GPU 算力**（H100/H200/B200）+ **Serverless/独享推理 API** + **`Forge` 统一多云控制面与托管 K8s** + **全球算力网格（Global Compute Grid）与算力金融化** | 抓住了“Neocloud 产能过剩/负债承压 vs. AI 团队采购碎片化”的结构错配，走 **轻资产软件 + 撮合/转售** 路线，避开 CoreWeave 式重资产高杠杆陷阱 |
| **团队与背景** | 2022 年成立于旧金山。创始人兼 CEO **Jasper Zhang（张越）**（北大数学本科、UC Berkeley 2 年数学博士、前 **Citadel Securities 量化研究员**、前 Ava Labs）；联合创始人兼原 CTO **Yuchen Jin（金宇晨）**（UW CS 博士、前 OctoAI/Apache TVM Relax 负责人）已于 **2026 年 4 月离职加入 Databricks**；2026 年底引入 **前 CME 芝商所首席经济学家 Blu Putnam** 主导算力指数与期货研究 | 基因已从“早期开源编译 + Crypto 科研团队”彻底转向 **“华尔街做市商（Citadel/CME/NYSE）+ 半导体与数据中心产业资本”** |
| **融资与背书** | 累计披露融资约 **`$50M`**：Pre-Seed `$725K`（2022.11）→ Seed `$7M`（2024.07）→ Series A `$12M`（2024.12，Variant/Polychain）→ **Series A-1 `$30M`（2026.10.27）**，由 **Intel CEO 陈立武（Lip-Bu Tan）的 Walden Catalyst 领投**，Dell Technologies Capital、General Catalyst、Vista Equity Partners 跟投，天使涵盖 **NYSE CTO、Citadel 高管、WhiteFiber/Vector Core 创始人** | 投资人阵容从 2024 年的纯 Crypto VC 升级为 **顶级半导体 + 企业软件 PE + 传统金融交易所** 盟友，极大增强了供给端（Neocloud）与企业买方信任 |
| **营收与盈利质量** | 2025 年中营收接近于零 → **2026 年 9 月年化运行率（Run-Rate）突破 `$80M+`** → 2026 年 10 月底 CEO 向 Business Insider 披露**已实现盈亏平衡（Break-Even）**，员工约 `42–50` 人，并给出 **2026 年底 `$150M` ARR 目标**；接入约 **30 家 Neocloud**、年化连接算力规模约 **`$200M`**，服务 **25 万+ 开发者** | **高增速且资本效率极强，但必须警惕“毛收入 vs. 净佣金”口径**：接入 `$200M` 算力而冲刺 `$150M` ARR，大概率含大量 **自营转售（Principal/Gross）** 口径；按平台 `10%` 抽佣或 `12%–25%` 综合毛利率折算，真实年化毛利约 **`$10M–$30M`**，刚好覆盖 ~50 人团队 `$12M–$18M` 费用实现盈亏平衡 |
| **前途总评** | **中期（1–3 年）具备显著上升空间，长期面临“双边去中介化”与“衍生品标准化”两场硬仗** | 最佳出路是把 **`Forge` 异构编排粘性** 做深、跑通 **Agent 自动化采买 API** 与 **二手算力转售市场**，从而从低毛利“GPU 二道贩子”进化为 **AI 算力时代的 Bloomberg + AWS Control Tower + 能源交易网格** |

---

## Q1：Hyperbolic.ai 到底在做什么？它经历了哪三代战略演进？

很多早期关注 AI + Crypto 的读者对 Hyperbolic 的印象还停留在 2024 年的“去中心化算力网络 + Proof of Sampling（PoSP）”。但到 2026 年 Q4，Hyperbolic 的产品重心与商业叙事已经非常务实，形成了清晰的 **三代演进路径**：

```mermaid
flowchart LR
    subgraph S1["Phase 1 · 2022–2024<br/>去中心化 AI 与可验证推理"]
        A1["PoSP 抽样证明协议<br/>(arXiv:2405.00295)"]
        A2["闲置消费/机房 GPU 聚合<br/>Polychain / Variant 领投"]
    end

    subgraph S2["Phase 2 · 2025–2026H1<br/>Open-Access GPU 云与推理 API"]
        B1["On-Demand / Reserved GPU<br/>H100 ~$2.89–3.19/hr · H200 $2.65–3.49/hr"]
        B2["OpenAI 兼容 Serverless API<br/>Llama 405B / DeepSeek R1 / Flux"]
        B3["零配额审批 · <1分钟拉起<br/>沉淀 20万→25万+ 开发者"]
    end

    subgraph S3["Phase 3 · 2026H2+（当前核心）<br/>Forge 控制面 + 全球算力流动性网格"]
        C1["Forge 统一控制面<br/>纳管 ~30 家 Neocloud（~$200M/yr 算力）"]
        C2["Managed K8s / Slurm 路线图<br/>跨云成本与截止期自动调度"]
        C3["Global Compute Grid & 算力衍生品<br/>二手算力转售 · 10%抽佣 · CFTC 实物交割提案"]
    end

    S1 -->|"去币化 · 聚焦真实生产需求"| S2 -->|"切入企业多云运维与算力交易"| S3
```

### 当前四大核心产品支柱拆解

1. **按需与预留 GPU 算力（On-Demand & Reserved GPU Compute）**
   - 提供 NVIDIA **H100、H200、B200** 裸金属与虚拟机实例，主打 **无配额审批、无最低采购门槛（支持单卡 H200 按小时起租）、1 分钟内拉起**。
   - **价格锚点**：2025 年 9 月推出 H200 按需 `$2.65/hr`（2026 年随市场供需动态浮动至 `$3.49/hr`），H100 SXM 2026 年下半年集中在 `$2.89–$3.19/hr`；客户需求稳定后可无缝转为 **Reserved 预留集群**（客户 Higgsfield 案例披露：转预留后较按需再降 **35%**，比市场其他报价低 **20%**）。
2. **Serverless 与单租户独享推理（Inference & Dedicated Hosting）**
   - 提供 OpenAI 兼容的按 Token 计费 API，底层基于 **vLLM / SGLang** 托管开源大模型（如 Llama 3.1 405B BF16/FP8、DeepSeek-R1/V3、视觉/文生图 Flux 等）。
   - 对有安全合规或 `100K+ tokens/min` 稳态高吞吐需求的企业，提供 **Dedicated Model Hosting（单租户私有端点，按小时计费，支持 BYO 权重）**。
3. **`Forge` 统一多云控制面与托管 K8s（当前融资重点）**
   - 行业痛点：全球已有 **300+ 家 Neocloud（区域/垂直 GPU 云厂商）**，每家厂商的裸金属硬件拓扑、IB/RoCE 网络配置、驱动版本、虚拟化和监控标准完全不统一。
   - **`Forge` 的架构价值**：在异构裸金属 GPU 集群之上抽象出 **统一控制面（Control Plane）**，将不同 Neocloud（已公开接入约 **30 家**，含 WhiteFiber、Vector Core Compute 等）的裸卡标准化为经过验证的可用集群，提供统一的 **资源供给、虚拟化、网络打通、Managed Kubernetes、推理托管与运维看板**；下一步路线图补齐 **Slurm 集群编排、自动扩缩容与统一数据服务**，最终实现“输入任务 + 预算 + 截止时间，平台跨云自动选卡并持续优化”。
4. **全球算力网格（Global Compute Grid）与算力金融化（差异化野心）**
   - 依托 CEO Jasper Zhang 的 **Citadel Securities 做市商基因** 与前 **CME 芝商所首席经济学家 Blu Putnam** 的研究支持，Hyperbolic 试图把 GPU 算力变成类似 **电力（Electricity）和大宗商品** 的流动性资产：
     - **供给侧变现**：闲置 GPU 接入平台出售，Hyperbolic 收取 **10% 平台服务费**，并用积分激励闲置挂单。
     - **需求侧转售与对冲**：允许买方把预留但未用完的 GPU 算力**回售到网格**，引入 Spot 竞价、动态定价与做市策略。
     - **CFTC 算力衍生品博弈（2026.10）**：Hyperbolic 已向美国商品期货交易委员会（**CFTC**）提交正式意见书，直指当前 CME（用 Silicon Data 指数）、ICE（用 Ornn 指数）、Nodal（用 Compute Desk 指数）筹备的现金结算 GPU 租赁期货存在指数失真与易被双边大单操纵的缺陷，**力推通过 API/SSH 交付的“实物交割（Physical Settlement）”GPU 衍生品合约**。

---

## Q2：Hyperbolic 的营收到底怎么样？数字背后有哪些“必须拆穿”的财务细节？

### 1. 公开披露的增长曲线（截至 2026 年 Q4）

| 时间节点 | 核心经营指标 | 信息来源与属性 |
| :--- | :--- | :--- |
| **2025 年初 / 年中** | 早期追踪机构估算 ARR 约 `$2.5M`；媒体报道 2025 年中实际营收接近于零，主要处于开发者获客阶段（`50K+` 注册用户） | VCPedia / CryptoBriefing（回顾报道） |
| **2026 年 9 月** | **年化营收运行率（Annualized Revenue Run-Rate）突破 `$80M+`** | CryptoBriefing（2026.10.26） |
| **2026 年 10 月底** | **连接约 30 家 Neocloud、年化接入算力约 `$200M`**；服务 **`250,000+` 开发者/工程师**；团队 **`42` 人**（预计年底达 `50` 人）；CEO 称公司**已实现盈亏平衡（Breaking Even）**，并**目标 2026 年底达到 `$150M` ARR** | Business Insider / Dealroom / PitchBook / Hyperbolic 官方 A-1 博客（2026.10.27） |

**核心客户验证**：官网与融资公告实名背书的 AI 团队包括 **Modal、Higgsfield、Daytona、HeyGen、Pika、RadixArk、Voio、Terray Therapeutics、Chai、Parasail、Prism ML** 以及 **MIT、CMU、Yale** 等高校实验室——这说明它的收入并非 Web3 刷量，而是真实的 **多模态视频/图像生成、AI Coding 沙箱（Daytona）、推理基础设施（Modal/RadixArk）** 等高耗卡 B2B 客户。

### 2. 架构师与投资人视角的“财务照妖镜”：毛营收（Gross）vs. 净抽佣（Net）

看到“50 人团队、仅花 `$20M` 前期融资就做到 `$80M+` Run-Rate 并冲刺 `$150M` ARR”，业内人士第一反应必须是拆解 **收入确认口径（Principal vs. Agent Accounting）**：

```mermaid
flowchart TB
    GMV["平台连接算力总规模<br/>~$200M / 年（~30 家 Neocloud）"] --> SPLIT{"合同收入确认方式"}
    SPLIT -->|"模式 A：自营转售 / 主责方（Principal）<br/>Hyperbolic 签预留/包销合同并直接开票"| GROSS["全额确认为 Gross Revenue<br/>$80M Run-Rate → $150M 目标"]
    SPLIT -->|"模式 B：撮合代理（Agent / Marketplace）<br/>仅收取 10% 平台费"| NET["按 10% 抽佣确认为 Net Revenue<br/>（高毛利软件/撮合收入）"]
    GROSS --> MARGIN["隐含综合毛利率估算：12%–25%<br/>→ 年化真实毛利（Gross Profit）约 $10M–$30M"]
    NET --> MARGIN
    MARGIN --> OPEX["50 人团队年化运营成本（OpEx）<br/>~$12M–$18M/年（旧金山工程师+销售）"]
    OPEX --> BE["结果吻合：2026 年 10 月实现盈亏平衡<br/>（Breaking Even）且资本效率极高"]
```

**三个必须看清的财务真相**：
1. **`$150M ARR` 是管理层年底前瞻目标，而非已审计历史营收**：2026 年 9 月实绩为 **`$80M+` 年化运行率**，四季度若要冲到 `$150M`，意味着单季环比几乎翻倍（大概率依赖多笔大客户预留集群转换大单）。
2. **高度疑似以 Gross Compute Resale（毛算力流水）为主体口径**：如果平台连接的总算力盘子约 `$200M/年`，而平台纯撮合抽佣率仅为 `10%`，纯佣金模式下 `$200M` GMV 最多只能产生 `$20M` 净收入，绝无可能对应 `$80M–$150M` ARR。因此，Hyperbolic 的 `$80M+` 必然有绝大部分采用 **主责方（Principal）转售口径**（即向 Neocloud 拿批发折扣、加价卖给 Higgsfield/Daytona 等客户并全额计收）。
3. **即便剥离转售水分，其商业健康度依然属于同赛道第一梯队**：按 `15%–20%` 综合毛利率估算，`$80M` 毛流水对应 **`$12M–$16M` 真实年化毛利**（若年底触达 `$150M`，则对应 `$22.5M–$30M` 毛利），在仅有 `42–50` 名员工、前期只融了 `$20M` 的前提下做到 **现金流/经营盈亏平衡**，单位人效和资本效率远胜烧钱买卡背债的重资产 Neocloud。

---

## Q3：竞品格局如何？Hyperbolic 在 AI 算力版图里卡在什么生态位？

2026 年的 GPU 云与算力市场已经高度分化为 **五大阵营**，Hyperbolic 并非直接与 AWS/Azure 或 CoreWeave 拼“谁买得起 25 万张卡”，而是卡在 **“聚合 + 编排 + 流动性”的元层（Meta-Cloud / Exchange Layer）**：

| 阵营与代表厂商 | 商业模式与资产属性 | 核心优势 | 核心短板 | 与 Hyperbolic 的直接竞争关系 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 超大规模公有云**<br/>Azure / AWS / GCP | 重资产自建 + 全栈 PaaS 生态 | 企业合规、VPC 安全、全球骨干网、统一账单与承诺消费抵扣 | GPU 牌价贵（H200 常达 `$6–$13.8/hr`）、配额审批慢、多云锁定 | **成本替代**：Hyperbolic 吃掉公有云溢出、创业公司/实验室预算敏感型工作负载 |
| **2. 一线重资产 Neocloud**<br/>CoreWeave / Nebius / Crusoe / Lambda | 重资产融资买卡 + 自建 IB 集群（CoreWeave 2025 IPO，25 万卡规模） | 大规模无阻塞 InfiniBand 预训练集群、成熟 K8s/Slurm（SUNK / Soperator）、自有并行存储 | 资本开支极重、**高债务杠杆**（CoreWeave 2026.10 股价腰斩至 ~$59 反映市场对债务与需求错配担忧） | **竞合关系**：一线巨头的万卡预训练 Hyperbolic 抢不动，但二三线 300+ Neocloud 是 Hyperbolic 的核心供给盟友 |
| **3. 算力订单簿与研究聚合**<br/>**SF Compute** / **Prime Intellect** | 轻资产算力交易（SF Compute 做订单簿撮合）或分布式训练/RL 平台（Prime Intellect） | SF Compute 价格发现极致（H100 低至 `~$1.82/hr`）；Prime Intellect 在去中心化训练与评测环境生态领先 | SF Compute 自助 VM 多为以太网，IB 需走销售；生态偏早期 | **最直接的正面竞品**：三者在“把算力变流动性商品 + 跨云聚合”赛道正面交锋，Hyperbolic 在营收规模与半导体/华尔街资本绑定上目前领先 |
| **4. 社区/开发态 GPU 市场**<br/>Vast.ai / RunPod | 轻资产长尾闲置卡市场 / 开发者 Serverless 容器 | Vast.ai 绝对低价；RunPod 开发者体验极佳、无服务器冷启动快 | 硬件异构严重、以太网为主、缺乏企业级统一控制面与金融对冲能力 | **向上降维**：Hyperbolic 借 `Forge` 和企业预留集群向 B2B 生产级上探，避开纯消费卡内卷 |
| **5. 推理/弹性云平台**<br/>Modal / Together / Fireworks | Serverless 推理 API 与弹性 GPU 容器平台 | 极致的推理引擎优化与开发者体验 | 底层仍需跨多云采购 GPU | **既是客户又是竞品**：注意 **Modal 本身是 Hyperbolic 官网展示客户**，但在 Serverless 推理 API 层存在局部重叠 |

---

## Q4：Hyperbolic 的前途如何？核心护城河与 6 大结构性风险深度拆解

### 一、看多逻辑（Bull Case）：为什么 Intel 陈立武、Dell、Vista 和华尔街大佬愿意在 2026 年重注？

1. **踩中“长周期重资产融资 vs. 短周期波动需求”的世纪结构痛点**
   - 2026 年 10 月 CoreWeave 股价从高点腰斩超 50%，核心不是 AI 没需求，而是 **数据中心折旧与债务是 5 年固定刚性周期，而大模型训练/推理/Agent 需求是按周甚至按小时剧烈波动的**。全球 300+ 中小 Neocloud 迫切需要一个“高利用率变现通道 + 价格对冲工具”，Hyperbolic 的轻资产模式天生站在结构红利一侧。
2. **Agentic AI 时代，“机器/Agent 自动买卡”需要可编程算力网格**
   - 如 Jasper Zhang 所言，未来最大的算力消费者不是跟 20 家云销售喝酒签 3 年合同的采购总监，而是 **按预算和截止时间通过 API 自动发现、比价、拉起和释放 GPU 的 AI Agent**。Daytona（GPU 沙箱）与 Modal 的采用已经初步验证了“API 化动态补卡”的真实刚需。
3. **顶配产业同盟形成“供给端 + 渠道端 + 金融端”稀缺壁垒**
   - **Walden Catalyst（Intel CEO 陈立武）+ Dell Technologies Capital**：直通服务器 OEM、芯片生态与全球数据中心建卡方；
   - **Vista Equity Partners（Robert F. Smith）**：直通全球庞大 B2B 企业软件资产池的需求侧分发；
   - **Citadel 团队 + NYSE CTO + 前 CME 首席经济学家 Blu Putnam**：如果算力期货/掉期真的在 2027 年落地监管，Hyperbolic 拥有全市场最稀缺的“真实现货交易流水 + 金融衍生品设计”复合团队。
4. **“先控软件控制面（`Forge`），再做交易流动性”的飞轮逻辑成立**
   - 单纯做撮合中介很容易被绕过（跳单）；但如果 Neocloud 靠 `Forge` 把裸卡标准化成可运维集群、买方靠 `Forge` 管理跨云 K8s/Slurm 与推理路由，Hyperbolic 就从“一次性中介”变成了 **控制面操作系统（Sticky Control Plane）**，进而掌握最真实的成交价与交割能力。

### 二、看空与风险（Bear Case）：必须紧盯的 6 大结构性风险

| 风险等级 | 风险维度 | 具体表现与潜在杀伤力 |
| :--- | :--- | :--- |
| 🔴 **高** | **低毛利“算力二道贩子”陷阱与双边跳单（Disintermediation）** | 若买方（如 Higgsfield、HeyGen）体量长大后直接绕过 Hyperbolic 与底层 Neocloud（如 WhiteFiber）签长期直采协议，Hyperbolic 会面临续约流失与毛利压缩（从 `15%–20%` 跌向 `<5%`）。必须靠 `Forge` 的跨云编排与多云容灾能力锁住客户。 |
| 🔴 **高** | **核心技术联合创始人流失（CTO 离职风险）** | 公开履历显示，联合创始人兼原 CTO **Yuchen Jin（金宇晨，Apache TVM/系统编译核心专家）已于 2026 年 4 月离职加入 Databricks**。在 `Forge` 多云异构控制面、Slurm、高性能网络虚拟化与统一数据服务进入深水区的关键窗口，底层系统工程领导力的延续性是重大变量。 |
| 🟠 **中高** | **大集群物理网络墙（IB/NVLink 难以真正“跨云池化”）** | 算力“像电一样可替代（Fungible）”在 **无状态推理、微调、单机/小集群测试与 Agent 沙箱** 成立；但在 **千卡级同步预训练与 MoE 跨机 EP 推理** 中，工作负载强依赖同机房无阻塞 400G/800G InfiniBand、高速并行存储（WEKA/Lustre）与数据重力（Data Gravity），跨云碎片拼卡根本跑不起来——这决定了 Hyperbolic 的天花板主要在 **推理、后训练、中小集群与弹性溢出市场**，而非万卡前沿预训练。 |
| 🟠 **中高** | **CFTC 算力衍生品监管滞后与硬件标准化难题** | CFTC 已将 CME/ICE/Nodal 的 GPU 租赁期货推迟至至少 **2027 年 1 月 8 日之后**；更重要的是，GPU 每 12–24 个月换代（H100→H200→B200→B300→Rubin），不同机房的供电、液冷、互联带宽、延迟与合规区域差异极大，**“实物交割”的标的标准化难度远高于原油或电力**。衍生品故事极可能 2–3 年内难以贡献实质利润。 |
| 🟡 **中** | **GPU 算力周期下行时的价格/库存风险** | 若采用 Principal 预留包销模式，一旦新一代芯片放量导致旧卡（H100/H200）租金断崖下跌，或大客户削减算力预算，自营转售部分可能产生负毛利敞口；同时价格下跌会直接压低按流水计提的 `$ARR` 增长表观数字。 |
| 🟡 **中** | **历史标签遗留与合规审计门槛** | 2024 年深度绑定 Crypto VC（Polychain、Variant、OKX Ventures 等）与 PoSP 叙事，虽然 2026 年已成功“去币化”转型企业级，但在传统世界 500 强、金融、医疗客户的供应商安全与合规审查中，仍不如 Azure/AWS 或上市的 CoreWeave/Nebius 具备天然信任背书。 |

---

## Q5：解决方案架构师（SA）与企业采购决策矩阵：什么时候该用 / 不该用 Hyperbolic？

| 业务场景 | 是否推荐 Hyperbolic | 推荐替代方案 | 架构师核心理由 |
| :--- | :--- | :--- | :--- |
| **AI 创业公司 / 多模态生成 / 推理突发扩容**（需快速拉起数十至数百张 H100/H200/B200，无配额等待） | ✅ **强烈推荐（作为主算力或弹性溢出层）** | RunPod / Modal / Nebius | 无配额门禁、1 分钟拉起、单卡可租，需求稳定后转 Reserved 可较市场省 20%–35% |
| **AI Agent 沙箱 / 按 API 动态编排 GPU 的开发者平台**（如 Daytona 类场景） | ✅ **推荐** | Modal / SF Compute | 原生 REST API + `Forge` 统一控制面适合程序化弹性调度与成本套利 |
| **多云套利与中小型 Neocloud 产能变现**（算力供给侧） | ✅ **推荐** | 自建销售团队 / SF Compute | 借助 `Forge` 快速将裸金属打包为托管 K8s/推理产品，付 10% 平台费换取 25 万开发者流量 |
| **千卡级前沿大模型同步预训练 / 重度跨机 MoE 全链路训练** | ❌ **不推荐** | CoreWeave / Nebius / Azure ND-GB200 / 自建 IB 集群 | 强依赖同机房无阻塞 IB/NVL72 超节点与本地并行文件系统，碎片化跨云池化不适用 |
| **强监管金融 / 医疗 / 政务核心生产数据推理** | ⚠️ **仅限 Dedicated 评估，通常不作为主选** | Azure AI Foundry / AWS Bedrock / 私有化集群 | 涉及主权数据驻留、SOC2/HIPAA/ISO 全链路合规、统一企业账单与不可抗力 SLA 追责 |

---

## ✅ 深度尽调与选型核对清单（Due Diligence & SA Checklist）

如果你是 **投资人、企业 CTO 或云解决方案架构师**，在未来 6–12 个月评估 Hyperbolic（作为合作方或投资标的）时，建议重点核验以下 **6 项硬指标**：

1. **收入口径拆分（最关键）**：要求披露 **Gross Compute GMV（毛算力流水）** vs. **Net Revenue / Gross Profit（净收入与分业务毛利率）**，以及软件控制面（`Forge` 订阅/编排费）占比是否在提升。
2. **客户留存与防跳单率（NDR）**：追踪前 20 大客户在合作满 12 个月后的净留存率（NDR），检验客户稳定后是否跳单直采底层 Neocloud。
3. **多云编排渗透率**：真实生产作业中，有多少比例真正使用了 **`Forge` 跨多 Neocloud 调度 / 自动故障转移**，而不是单纯把 Hyperbolic 当作单家低价券商。
4. **二手算力转售（Global Compute Grid）GA 进度**：观察 2027 年上半年是否真正上线可规模成交的 **客户间预留算力二级转售市场**，而不仅停留在 PR 愿景。
5. **技术领导层补强**：确认原 CTO Yuchen Jin 离职后，新任系统架构/基础设施负责人能否如期交付 **Slurm 支持、统一数据服务与多云网络互联性能**。
6. **CFTC 与算力指数进展**：关注 2027 年 1 月 8 日之后 CFTC 对 GPU 租赁期货的裁决方向——若监管倒向标准化实物交割或采信多源透明成交机制，Hyperbolic 将获得极高期权估值。

---

## 📚 核心参考来源（Verified Sources · 2024–2026）

- Hyperbolic Official Blog (2026-10-27): *Announcing Hyperbolic's $30M Series A1 Funding — Building Liquidity and Orchestration Platform to Unify Global AI Compute* (`hyperbolic.ai/blog/a1-funding`)
- Hyperbolic Official Research (2026-11-02, by Blu Putnam): *GPU Rental Indices Challenges: Let Me Count the Ways* (`hyperbolic.ai/blog/gpu-rental-indices-challenges`)
- CFTC Public Docket (2026-10-19): *Hyperbolic Comment Letter on Compute Derivatives & Physical Settlement* (`downloads.regulations.gov/CFTC-2026-1850-0050/attachment_1.pdf`)
- Business Insider / Dealroom / CryptoRank / AI Funding Tracker (2026-10-27): *$30M Series A-1 led by Walden Catalyst, Break-Even status, ~30 Neoclouds, ~$200M annual connected compute, $150M YE2026 ARR target*
- CryptoBriefing (2026-10-26): *Ex-Citadel quant's Hyperbolic builds a GPU marketplace to hedge AI demand risk* (`$80M+` run-rate by Sep 2026, `10%` supply fee)
- PitchBook & LinkedIn / Anchor Terminal (2026-10–11): Headcount (~42–50), funding history (~$50M total), co-founder Yuchen Jin transition to Databricks (Apr 2026)
- arXiv:2405.00295: *Proof of Sampling: A Nash Equilibrium-Based Verification Protocol for Decentralized Systems*
