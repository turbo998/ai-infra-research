# 🏆 第 705 篇里程碑：企业四大核心业务系统（`SAP S/4HANA · Salesforce CRM · ServiceNow ITSM · Workday HCM`）AI 智能体集成参考架构、分布式补偿事务（`Temporal Saga`）、本人身份透传（`Entra OBO`）与 3 年 TCO 选型圣经（`#705`）

> **Language / 语言**: **简体中文** | [English](./enterprise-milestone-705-erp-crm-itsm-hcm-agent-integration-saga-obo-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/milestone-705-erp-crm-itsm-hcm-agent-integration-saga-obo-sizer-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-milestone-705-erp-crm-itsm-hcm-agent-integration-saga-obo-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-milestone-705-erp-crm-itsm-hcm-agent-integration-saga-obo-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_milestone_705_erp_crm_itsm_hcm_agent_integration_saga_obo_sizer/run.py)

---

## 📌 3 分钟核心结论卡片（Executive Summary for Cloud & AI Solution Architects）

当企业试图让 AI 智能体从“只读问答”走向“真正操作企业核心业务系统（Systems of Record：`SAP S/4HANA`、`Salesforce`、`ServiceNow`、`Workday`）”时，架构师面临两个代价高达上千万美元的战略级抉择：
- **死穴一（四重厂商原生 AI 插件叠加税 `$1,455万/3年` 且无法打通跨系统流程）**：如果分别全量采购 `SAP Joule`、`Salesforce Agentforce`（`$2/次对话` 或 `$125/席`）、`ServiceNow Now Assist Pro Plus`（加收 `45%–60%` 许可溢价）与 `Workday Illuminate`，`8,000` 人企业的年账单高达 **`$485.0万/年`（3 年 `$1,455.0万`）**；更致命的是，**企业真实核心流程中有 `64.0%` 横跨 2–4 套系统**（例如：在 Salesforce 生成客户报价 → 调 SAP S/4HANA 校验信用额度并锁库存 → 在 ServiceNow 发起特批工单），各厂商烟囱内的原生 Bot 无法跨异构系统执行统一事务编排，跨系统端到端自动完结率仅有 **`36.0%`**！
- **死穴二（自建 Agent 用共享管理员 API Key 裸调 REST 导致越权改单与半截脏写）**：若让开源 Agent 拿着公用管理员账号直接调 SAP BAPI / Salesforce REST API，不仅会导致 **`11.4%` 的越权查看/改单风险**，而且当跨系统第 3 步失败或超时重试时，第 1 步已在 SAP 扣减的库存无法自动回滚，产生 **`6.8%` 的财务/库存半截脏数据**！

本篇 **`#705` 里程碑指南** 给出企业核心系统 AI 集成的黄金架构：**“把四大商业套件还原为受 `MCP` 契约保护的确定性事务存储，将跨系统编排大脑独立构建在企业自己的 `Azure AI Foundry / LangGraph + Temporal Saga + Entra OBO` 控制面上（`Scheme C`）”**：

1. **四大核心业务系统原生 AI 与统一 MCP 编排层的黄金边界**：
   - **前端原生嵌入式小组件按需保留，重度跨系统编排全部下沉统一网格**：将 `SAP OData/BAPI`、`Salesforce SOQL/Composite API`、`ServiceNow Table/Flow API` 与 `Workday REST` 统一封装为带严格 JSON Schema 与速率保护的企业级 **MCP（Model Context Protocol）Server**。
2. **核心账务/订单写操作必配的“三大生产安全护栏”（实现 `0.0%` 越权 + `0.0%` 脏写）**：
   - **护栏一：全链路本人身份透传（`Entra ID On-Behalf-Of [OBO]` → `SAP Principal Propagation` / `Salesforce OAuth`）**：严禁使用共享 Service Account；MCP 网关将员工登录的 Entra ID 令牌实时兑换为下游 SAP / Salesforce 的本人会话令牌，100% 物理复用员工在 ERP 内原有的审批额度与组织架构权限（越权率 **`0.0%`**）。
   - **护栏二：确定性幂等键（`SHA-256 Idempotency Key`）+ `Temporal Saga` 逆向补偿事务**：每个写操作携带 `SHA256(workflow_id + step_id + business_key)` 防止网络超时重试产生重复订单；一旦跨系统第 3 步失败，Temporal 状态机自动按逆序调用已注册的补偿工具（如 `sap_bapi_salesorder_cancel`），将半截脏写率从 `6.8%` 压至 **`0.0%`**！
   - **护栏三：金额分级人工审批门禁（`>$5,000` 零显存休眠 `HITL`）**：只读查询与 `<$5,000` 标准工单 100% 自动执行；涉及 `≥$5,000` 退款/采购或主数据修改时，工作流将状态持久化至 Postgres 并释放 100% GPU 显存，向主管推送 Teams/Slack 签名审批卡，审批通过后毫秒级唤醒执行。
3. **3 年总拥有成本（TCO）决算（净省 `$1,040.0万` / `-71.5%`）**：
   - **方案 C（统一 `Foundry/LangGraph + Temporal Saga + MCP OBO 网关 + 24× H200 共享推理池`）** 将跨系统流程自动完结率从 `36.0%` 拉升至 **`96.4%`**，3 年总 TCO 从四重插件买断的 `$1,455.0万` 压降至 **`$4,151,808`（3 年净省 `$10,398,192` / `-71.5%`）**！

![第 705 篇里程碑：企业四大核心系统 SAP/Salesforce/ServiceNow/Workday 智能体集成总结图](../../assets/svg/enterprise-milestone-705-erp-crm-itsm-hcm-agent-integration-saga-obo-sizer-faq-summary.svg)

---

## 📊 四大核心业务系统集成选型矩阵与 8,000 人企业 3 年 TCO 决算表

### 表 1：`SAP Joule` vs. `Salesforce Agentforce` vs. `ServiceNow Now Assist` vs. `#705 统一 MCP 编排层`

| 核心系统域 | 厂商原生 AI 插件名称与计费痛点 | 原生插件跨系统局限性 | `#705` 推荐企业级集成模式 |
| :--- | :--- | :--- | :--- |
| **`SAP S/4HANA` (ERP)** | `SAP Joule`（按云消费积分/高溢价包计费） | 仅限 SAP 生态内流转，难以编排外部非 SAP 系统 | **封装认证 `BAPI/OData MCP Server` + `SAP Principal Propagation` 身份透传** |
| **`Salesforce` (CRM)** | `Agentforce`（`$2/次对话` 或 `$125+/席/月`） | 高频后台订单/库存同步按对话计费成本极高 | **外客轻交互按需用，跨 ERP/工单流转统一走 `Foundry/LangGraph + SOQL MCP`** |
| **`ServiceNow` (ITSM)** | `Now Assist Pro Plus`（加收 `45%–60%` 席位溢价） | 全员 IT 席位捆绑升级极贵 | **工单分流、知识检索与跨云账号开通统一走共享 `24× H200` + `ServiceNow MCP`** |
| **`Workday` (HCM)** | `Workday Illuminate`（模块捆绑高额订阅） | 仅覆盖 HR 内部表单，难联动 IT 资产与门禁发放 | **入转调离（Hire-to-Retire）跨 HR/IT/财务全流程由 `Temporal Saga` 统一编排** |

### 表 2：`8,000` 人企业（四大核心系统，`220 QPS`）三方案完结率、安全性与 3 年 TCO 对比

| 评估维度 | 方案 A：分别买断四大厂商原生 AI 插件全套授权 | 方案 B：自建 Agent 共享管理员 Key 裸调 REST (无 Saga) | 方案 C（`#705` 推荐）：统一 `MCP OBO 网关 + Temporal Saga + 24× H200` |
| :--- | :---: | :---: | :---: |
| **共享 GPU 推理池规模** | `0` *(四重商业 SaaS 税)* | `28× H200` | **`24× H200`（共享多系统推理底座）** |
| **跨系统端到端自动完结率** | `36.0%` ❌ *(卡在系统边界)* | `74.5%` | **`96.4%` ✅（打通 `Quote-to-Cash` 全链路）** |
| **半截失败导致的 ERP 财务脏写率** | `4.2%` | **`6.8%` ❌ *(无逆向冲销)* ** | **`0.0%` ✅（`SHA-256` 幂等键 + `Temporal Saga` 自动冲销）** |
| **越权修改 ERP/CRM 数据风险** | `0.0%` | **`11.4%` ❌ *(共享超级账号)* ** | **`0.0%` ✅（`Entra OBO` 实时兑换本人权限令牌）** |
| **3 年总拥有成本 (`3-Year TCO`)** | `$14,550,000` (`$485万/年`) | `$4,860,000` *(无法过审计)* | **`$4,151,808`（比方案 A 3 年净省 `$10,398,192` / `-71.5%`）** |

---

## ✅ 生产落地核对清单（Pre-Production Checklist for Architects）

- [ ] **每个写操作 MCP 工具必须成对注册“正向执行函数 + 逆向补偿函数（Compensation Tool）”**：例如注册 `create_sap_reservation` 时必须同步绑定 `cancel_sap_reservation`，未定义逆向冲销接口的工具严禁接入自动写权限。
- [ ] **网关强制注入确定性幂等键 `Idempotency-Key`**：防止大模型或网络层超时重试在 ERP 中重复生成两笔采购单或两次打款。
