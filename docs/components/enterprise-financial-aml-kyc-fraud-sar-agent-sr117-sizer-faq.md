# 企业金融反洗钱（AML/KYC）调查与实时交易反欺诈 SAR 报告生成平台选型（`NICE Actimize/Feedzai GenAI` vs `金融主权云 PTU` vs `双轨 <7.8ms GBDT + 12×H200 内网 SAR Agent`）及 `SR 11-7` 合规指南

> **关联导航**：[English Version](./enterprise-financial-aml-kyc-fraud-sar-agent-sr117-sizer-faq.en.md) · [H5 交互精学页](../h5/financial-aml-kyc-fraud-sar-agent-sr117-sizer-lab.html) · [HTML 交互容量计算器](../reports/enterprise-financial-aml-kyc-fraud-sar-agent-sr117-sizer.html) · [7-Card 4:5 测评报告](../reports/enterprise-financial-aml-kyc-fraud-sar-agent-sr117-sizer-cards.html) · [可复现实验](../../experiments/enterprise_financial_aml_kyc_fraud_sar_agent_sr117_sizer/run.py)

![Enterprise Financial AML/KYC & Real-Time Fraud SAR Agent Summary](../../assets/svg/enterprise-financial-aml-kyc-fraud-sar-agent-sr117-sizer-faq-summary.svg)

---

## 一、 核心结论卡片（3 分钟速读）

| 评估维度 | 传统垂直反洗钱套件 + 商业 GenAI 插件（按告警量计费） | 金融主权云托管特征库 + 专属 PTU | **双轨快慢解耦架构（Path A `<7.8ms` `4×L40S` GBDT + Path B 内网 `12×H200` SAR Agent）** |
| :--- | :--- | :--- | :--- |
| **3 年总 TCO（`10,000 TPS` 支付评分 + 月 `12 万` 宗告警调查）** | `$8.28M` | `$5.64M` | **`$2.14M`（节省 `$6.14M` / `-74.2%`）** |
| **同步支付通道拦截延迟（`P99`，红线 `<15 ms`）** | `14.2 ms` | `19.8 ms`（跨网超标） | **`7.8 ms`（Redis 图特征 + L40S GBDT/GNN）** |
| **规则误报率削减幅度（False Positive Reduction）** | `-42.0%` | `-58.5%` | **`-76.4%`（多跳资金环图特征 + 实体对齐）** |
| **合规调查员单案 SAR 报告撰写耗时** | `18.5 min / 案` | `11.2 min / 案` | **`5.5 min / 案`（较人工 `42 min` 缩短 `86.9%`）** |
| **无流水证据支撑的虚构指控率（Citation Error）** | `1.4%` | `0.9%` | **`0.0%`（强制绑定 `[TXN_ID]` 数据库主外键校验）** |
| **美联储 `SR 11-7` / 欧盟高风险 AI 可解释与版本锁死** | 黑盒厂商权重 | 云端 API 静默升级风险 | **`100%` 权重 SHA-256 冻结 + 全量 SHAP/证据链落盘** |

**一句话架构师裁决**：
在银行卡清算、跨境电汇（SWIFT）与反洗钱（AML/KYC）场景中，**绝对禁止把大模型放进 `<15 ms` 的同步支付授权主链路**（会导致支付超时拒付），也**绝对禁止让 LLM 在没有交易流水主键强绑定的情况下自由发挥撰写可疑交易报告（SAR）**。最佳生产架构是 **“Path A/B 快慢双轨解耦 + SR 11-7 确定性证据锁”**：
- **Path A（同步支付主链路，`10,000 TPS`，`P99 = 7.8 ms`）**：由内存图特征库 + **`4× L40S`** 运行 `XGBoost / LightGBM + 2-Hop GNN` 实时打分并输出 `SHAP` 特征贡献度，零大模型参与；
- **Path B（异步反洗钱调查与 SAR 叙事生成，月均 `12 万` 宗告警）**：由物理隔离内网的 **`12× H200`（锁死版本号的 `Qwen2.5-72B-FP8` / `Llama-3.3-70B-FP8`）** 自动拉取 KYC 档案、制裁名单与资金流转子图，生成带强制 `[TXN_ID]` 引用标签的监管标准 SAR 草稿；每一处金额与交易对手必须经确定性 SQL 对账核验（`0.0%` 虚构引用），将合规官单案审核时间从 `42 分钟` 压至 **`5.5 分钟`（提效 `86.9%`）**，3 年净省 **`$6.14M`（`-74.2%`）**。

---

## 二、 灵魂拷问 Q&A（架构师选型避坑）

### Q1：为什么银行监管机构（美联储 `SR 11-7` / 金管局模型风险管理指引）严禁反洗钱模型使用公有云滚动更新的闭源 API？
监管审计要求 **“半年后的复查必须对同一笔历史可疑交易复现一模一样的风险评分与证据链”**。公有云 SaaS API 的后台权重微调或路由变更会破坏模型可复现性（Model Reproducibility）。内网部署必须将模型权重镜像的 `SHA-256`、`temperature=0.0`、`seed=42`、Prompt 模板版本及输入特征快照写入不可篡改的 WORM 审计表。

### Q2：如何保证 LLM 生成的 SAR 报告中每一笔电汇金额、时间和可疑理由都 `100%` 真实可查？
采用 **“锚点式证据生成（Citation-Grounded Generation）”**：LLM 不直接输出自由文本数字，而是输出结构化句式与交易引用标签（如 `嫌疑主体于 {{TXN_8891.timestamp}} 向空壳公司划转 {{TXN_8891.amount_usd}} [Ref: TXN_8891]`），由后置确定性校验器反向查库核验所有 `TXN_ID` 是否真实属于当前案件子图。

---

## 三、 端到端系统参考架构（Mermaid）

```mermaid
flowchart LR
    A["实时支付/电汇流 (10,000 TPS)<br/>硬 SLA < 15ms P99"] --> B["Path A: 同步毫秒级风控闸门 (4× L40S)<br/>内存实时特征 + GBDT/2-Hop GNN (7.8ms P99) + SHAP"]
    B -- "98.8% 正常交易" --> C["毫秒级放行清算"]
    B -- "1.2% 高危拦截/可疑告警 (12万宗/月)" --> D["Kafka 异步案件队列 + Neo4j/ClickHouse 资金子图"]
    D --> E["Path B: 内网隔离 SAR 调查 Agent (12× H200)<br/>锁死权重 SHA-256 · 聚合 KYC/制裁名单/多跳流水"]
    E --> F["确定性 [TXN_ID] 主键与金额对账校验器<br/>0.0% 虚构流水 · SR 11-7 WORM 审计落盘"]
    F --> G["合规分析师复核台<br/>单案耗时 42min → 5.5min (-86.9%)"]
```

---

## 四、 生产落地 Checklist
- [ ] **物理隔离快慢双轨**：同步支付网关（Path A）与大模型推理池（Path B）严禁共享同一网络队列或同步 RPC 调用。
- [ ] **`SR 11-7` 确定性四元组归档**：每份生成的 SAR 草稿必须落盘 `(model_weights_sha256, prompt_template_v, feature_snapshot_hash, citations_verified=true)`。
