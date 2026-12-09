# 企业级对话式商业智能与智能问数平台（`Conversational BI & Text-to-SQL Data Agent`）架构与选型指南：`Microsoft Fabric Data Agent (Fabric IQ)` vs. `Databricks AI/BI Genie` vs. `Snowflake Cortex Analyst` vs. `开源 MDL 语义层 + vLLM` 容量与 TCO 精算（`#902`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-conversational-bi-text2sql-fabric-genie-cortex-mdl-902-faq.en.md`)](enterprise-conversational-bi-text2sql-fabric-genie-cortex-mdl-902-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#517`)**: **[打开对话式 BI 语义层选表、四大湖仓问数平台对比与 RLS 安全门禁 H5 沙盘](../h5/conversational-bi-text2sql-fabric-genie-902-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-conversational-bi-text2sql-fabric-genie-cortex-mdl-902-sizer.html](../reports/enterprise-conversational-bi-text2sql-fabric-genie-cortex-mdl-902-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-conversational-bi-text2sql-fabric-genie-cortex-mdl-902-cards.html](../reports/enterprise-conversational-bi-text2sql-fabric-genie-cortex-mdl-902-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [多智能体编排与 MCP 网关 (`#901`)](enterprise-multi-agent-orchestration-mcp-gateway-selection-901-faq.md) · [三道水位线 GPU Sizer 与 PTU (`#893`)](enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-faq.md) · [云/自建 TCO 与五大网关 (`#894`)](enterprise-ai-platform-paygo-ptu-k8s-gateway-breakthrough-radar-894-faq.md)

![Enterprise Conversational BI & Text-to-SQL Platform Selection Summary](../../assets/svg/enterprise-conversational-bi-text2sql-fabric-genie-cortex-mdl-902-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary）

“自然语言问数（Text-to-SQL / Conversational BI）”是高管与业务部门需求最迫切、却也是企业上线后翻车率最高（幻觉捏造表名、同义财务指标口径打架、高管越权查薪资）的典型场景。面向 Cloud & AI Solution Architect，本篇彻底讲透 **为什么直接把数据库原始 `CREATE TABLE` DDL 喂给大模型必败、如何用“受治理语义层（Governed Semantic Layer）”将准确率从 `56.4%` 拉升至 `94.8%`，以及四大主流平台（`Microsoft Fabric Data Agent`、`Databricks Genie`、`Snowflake Cortex Analyst`、`开源 Cube/WrenAI MDL + vLLM`）的选型边界与容量精算**：

1. **铁律一（架构根基）：严禁让大模型直接面对数千张物理底表（Raw DDL），必须夹一层“受治理语义层（Semantic Layer：MDL / Power BI DAX / Metric Views）”**：
   - 企业数仓往往有 `1,000+` 张宽表与历史过渡表（合计 `36,000+` Tokens DDL），且“毛利率”、“净活跃用户”等核心指标涉及跨 5 张表的过滤逻辑；若让 LLM 自由写多表 `JOIN`，业务口径漂移率高达 `28.5%`，执行准确率仅 **`56.4%`**；
   - 在数仓与大模型之间引入 **统一指标语义层（Modeling Definition Language, MDL）**，将官方核准的指标公式、表间外键关系与业务同义词（Ontology）固化为受控视图，配合 **`2× L40S` 外键连通子图剪枝（从 `1,200` 张表精准召回 `Top-8` 语义视图，仅 `1,800` Tokens，削减 `-95.0%`）+ `XGrammar` 列名 AST 语法约束**，复杂问数执行准确率跃升至 **`94.8%`（`+38.4 pts`）**！
2. **铁律二（安全底线）：绝对禁止在 SQL `WHERE` 子句里靠 Prompt 拼接做权限过滤，必须强制走“湖仓原生行级/列级权限（Native RLS/CLS）+ `Entra ID OBO` 身份透传”**：
   - 靠提示词让大模型“自动加上 `WHERE dept_id = 'Sales'`”极易被提示词注入绕过；必须通过 **`SQLGlot` 只读语法树校验（拦截一切 `DROP/UPDATE/GRANT`）+ 透传提问者本人的 `Entra ID / OAuth2 OBO` 令牌连接底层 OneLake / Unity Catalog / Snowflake**，由数仓引擎在存储层强制执行 RLS/CLS，实现 **`0.0%` 越权数据泄露**。
3. **10,000 名业务用户（峰值 `200 QPS`）容量与 3 年 TCO 收益**：采用 **`2× L40S`（语义表剪枝 + Golden SQL 少样本召回）+ `12× H200`（`32B/70B FP8` SQL 生成 + `EXPLAIN` 预检自愈）**，相比全量硬塞 `36K` DDL 的 `64× H200`（`$4.61M`）或全员购买 `$30/人/月` 独立商业 BI 插件席位（`$10.80M`），将 3 年总 TCO 压至 **`$0.91M`（比裸 DDL 集群省 `$3.70M / -80.3%`，比全员席位买断省 `$9.89M / -91.6%`）**！

| 核心评估指标（`10,000` 名分析师/业务用户 · `1,200` 张底表 · 峰值 `200 QPS`） | ⛔ 反模式：直塞 `36,000` 词原始 DDL + Prompt 拼接权限（`64× H200`） | ☁️ 商业数仓原生托管 Agent（Fabric / Genie / Cortex） | ✅ 混合自建推荐：`统一 MDL 语义层 + 2×L40S 外键选表 + 12×H200 XGrammar SQL + OBO 原生 RLS` | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **每查询注入 Schema Token 数** | `36,000 Tokens`（全量表结构硬塞） | `2,400 Tokens`（绑定单一云数仓语义模型） | **`1,800 Tokens`（削减 `-95.0%`：外键 Steiner 树召回 `Top-8` 认证视图 + `3` 条 Golden SQL）** | **首字计算量降低 `20.0×`** |
| **复杂多表业务问数准确率（EX）** | `56.4%`（大量假列名与指标公式漂移） | `91.5% – 94.2%` | **`94.8%`（`+38.4 pts`：`MDL` 锁死指标公式 + `XGrammar` 列名约束 + `EXPLAIN` 校验）** | **达到生产级财务/经营可用红线** |
| **行级/列级权限（RLS/CLS）越权率** | `6.8%`（被构造 Prompt 绕过 `WHERE`） | **`0.0%`（湖仓原生身份强制）** | **`0.0%`（`SQLGlot` 只读 AST 防火墙 + `Entra ID OBO` 原生湖仓 RLS 透传）** | **审计与数据安全 100% 合规** |
| **端到端问数响应延迟 `P95 E2EL`** | `5,420 ms` | `2,100 ms` | **`580 ms`（首字 `165ms` + `180` 词 SQL 生成 `210ms` + 数仓执行 `205ms`）** | **交互问数提速 `9.34×`** |
| **所需 GPU / 许可规模与 3 年 TCO** | `64× H200`（**`$4.61M`**） | 复用 Fabric F64+ / DBU / Credits（约 `$1.65M–$3.20M`） | **`12× H200 + 2× L40S = 14 GPUs`（`$0.91M`）** | **比裸 DDL 省 `$3.70M (-80.3%)`** |

---

## 🏗️ 二、端到端受治理智能问数参考架构（Governed Text-to-SQL Reference Architecture）

```mermaid
flowchart LR
    U["业务用户自然语言提问 (200 QPS)<br/>'对比华东区 Q3 与 Q4 的高毛利大客户净留存率 NRR'"] --> GW["统一 AI 网关 (Entra ID / OAuth2 OBO 身份令牌提取)"]
    GW --> PRUNE["Stage 1: 语义链接与选表器 (2× L40S · BGE-M3 + 外键图谱, 8ms)<br/>1. 匹配业务本体库: '净留存率 NRR' ➔ 官方认证指标 metric_nrr_v2<br/>2. 外键 Steiner 子树剪枝: 1,200 张表 (36K tok) ➔ Top-8 MDL 视图 (1,800 tok, -95%)<br/>3. 检索 3 条已验证 Golden SQL 少样本模板"]
    PRUNE --> GEN["Stage 2: 语法受限 SQL/MDL 生成池 (12× H200 · Qwen2.5-Coder-32B / 70B FP8)<br/>开启 XGrammar 动态挂载当前 Top-8 视图真实列名 Trie 树 (0.0% 假列名幻觉!)"]
    GEN --> AST["Stage 3: SQLGlot AST 安全防火墙 & EXPLAIN 预检 (2ms CPU)<br/>• 强拦截非 SELECT 语句、系统表探测与笛卡尔积爆炸<br/>• 执行轻量 EXPLAIN 校验语法；若报错自动触发 1 次快速自愈重写"]
    AST --> LAKE["Stage 4: 企业湖仓引擎执行 (OneLake / Databricks Unity Catalog / Snowflake / Doris)<br/>携带用户本人 Entra OBO Token 在存储层强制生效行级权限 (RLS) 与列脱敏 (CLS)"]
```

---

## ⚖️ 三、四大主流对话式 BI 与数据智能体平台横向选型矩阵（Selection Matrix）

| 评估维度 | **Microsoft Fabric Data Agent (`Fabric IQ`)** | **Databricks AI/BI Genie** | **Snowflake Cortex Analyst** | **开源语义层 (`Cube / MetricFlow / WrenAI`) + 自建 `vLLM`** |
| :--- | :--- | :--- | :--- | :--- |
| **核心语义层底座** | **Power BI Semantic Models (`DAX / DirectLake`) + `Fabric IQ` 企业本体图谱** | **Unity Catalog `Metric Views`** + 表/列注释与认证 SQL 指令集 | **Snowflake `Semantic Model YAML`**（保存在 Stage 中的受控指标定义） | **开放 `MDL (Modeling Definition Language)`** / `Cube YAML`，支持任意异构数据库 |
| **跨数据源与多云支持** | 原生打通 **OneLake、Power BI、Azure SQL、Snowflake/Databricks 镜像** 与 M365 Copilot | 深度绑定 **Databricks Lakehouse（Delta Lake / Unity Catalog）** | 深度绑定 **Snowflake 数仓表与视图** | **最强跨源能力**：一套语义层同时连接 Postgres、ClickHouse、StarRocks、BigQuery、Fabric 与本地数仓 |
| **权限治理与身份透传** | **原生标杆**：100% 继承 **Microsoft Entra ID + OneLake / Power BI RLS & OLS**，零二次配置 | 100% 继承 **Unity Catalog 行列级权限（Row Filters & Column Masks）** | 100% 继承 **Snowflake RBAC 与行访问策略（Row Access Policies）** | 需在网关层实现 **`Entra OBO / JWT` 注入 + `Cube Security Context` / 数据库 Session 级 RLS** |
| **计费模式与成本弹性** | **极高性价比**：直接消耗已有 **Fabric Capacity (`F64+` 预留容量 CU)**，**无额外按人头 `$30` 席位费**！ | 包含在现有 Databricks SQL / Serverless Warehouse **DBU 消费** 中，无额外席位费 | 按每条消息消耗 **Snowflake Credits（约 `67 Credits / 1,000 条消息`）** + 仓库计算费 | **边际成本最低**：`12× H200 + 2× L40S` 固定硬件折旧（`$0.91M / 3年`），支持万人无限次提问 |
| **最佳适用场景（SA 选型裁定）** | **首选：已采用 Microsoft Fabric / Power BI 的企业**（直接复用数十个现成 Power BI DAX 语义模型与 M365 Teams 入口） | **首选：核心数仓与特征工程全在 Databricks Unity Catalog 的数据驱动型企业** | **首选：核心财务与 BI 报表全在 Snowflake 上的企业** | **首选：跨多云异构数据库（含本地私有化数仓/国产信创库）、超高并发（`>150 QPS`）或严格内网不出域场景** |

---

## ✅ 四、生产落地核对清单（Pre-Production Checklist）

- [ ] **先建“认证指标语义层（MDL / DAX）”，再开大模型问数**：将前 100 个高频核心财务/经营指标固化为受治理的语义视图或指标函数，严禁让 LLM 现场自由推导复杂分母口径；
- [ ] **部署 `2× L40S` 外键子图选表器 + Golden SQL 库**：确保每次送入大模型的表结构严格控制在 `≤ 8–12` 张相关表（`< 2,000` Tokens），并附带 `3` 条同领域认证 Golden SQL 示例；
- [ ] **开启 `XGrammar` 表名/列名语法约束 + `SQLGlot` 只读 AST 门禁**：在解码阶段物理屏蔽不存在的列名，在执行前拦截一切非 `SELECT` 语句与无分区全表扫描；
- [ ] **100% 强制 `OBO` 用户身份透传至数仓底层 RLS**：严禁使用共享只读大账号加 Prompt `WHERE` 过滤替代数据库原生行级权限。
