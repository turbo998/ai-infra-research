# 企业级 Text-to-SQL、智能问数与对话式 BI（Conversational BI & Data Agent）架构与平台选型指南：`Microsoft Fabric Data Agent` vs. `Databricks AI/BI Genie` vs. `Snowflake Cortex Analyst` vs. `开源 MDL (WrenAI/Cube) + vLLM/SGLang` 语义层治理、行级权限（`RLS`）与容量 TCO 测算（`#702`）

> **Language / 语言**: **简体中文** | [English](./enterprise-conversational-bi-text2sql-fabric-genie-cortex-vllm-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/conversational-bi-text2sql-fabric-genie-cortex-vllm-sizer-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-conversational-bi-text2sql-fabric-genie-cortex-vllm-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-conversational-bi-text2sql-fabric-genie-cortex-vllm-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_conversational_bi_text2sql_fabric_genie_cortex_vllm_sizer/run.py)

---

## 📌 3 分钟核心结论卡片（Executive Summary for Cloud & AI Solution Architects）

在企业数据中台落地“对话式 BI / 智能问数（Text-to-SQL Data Agent）”时，最常见的翻车现场是：**把企业数仓里 `800` 张物理底层表的 `CREATE TABLE` 原始 DDL（每次请求拼接高达 `24,000 Tokens`）直接丢给 `70B` 大模型写 SQL**——结果不仅每次查询耗时高达 `4.85 秒`、需要 `48× H200` 撑场面，而且因为物理表名缩写晦涩、多表 `JOIN` 路径歧义以及各部门对“净毛利率 / 有效复购”等业务指标口径不一致，**生成的 SQL 执行准确率仅有 `54.2%`**；更危险的是，若使用共享数据库超级账号执行生成的 SQL，极易触发 **`14.5%` 的跨部门薪资/业绩越权泄露事故**！

针对 **`15,000` 名业务人员（覆盖 `800` 张企业湖仓表，峰值 `120 QPS`）** 的企业智能问数平台，本指南给出四大主流方案选型矩阵与 **“MDL 认证语义层 + Golden-SQL 少样本检索 + AST 只读门禁 + 数据库原生 RLS”** 五步参考架构：

1. **四大主流对话式 BI 与智能问数平台横向选型边界**：
   - **① `Microsoft Fabric Data Agent` + `Power BI Copilot`（OneLake 原生）**：直接复用企业已建好的 **Power BI 语义模型（DAX 度量值、认证表关系与对象/行级安全 RLS）**，按 Fabric 容量池（如 `F64`）计费而无需为 `15,000` 名低频阅读者按人头买单，是已采用 Microsoft Fabric / Power BI / Teams 企业的首选（准确率 `93.2%`）。
   - **② `Databricks AI/BI Genie`（Unity Catalog Metric Views）**：深度绑定 Unity Catalog 血缘、认证 SQL 函数与行列掩码，最适合核心 Delta Lake 数据工程与机器学习全在 Databricks 上的企业（准确率 `93.5%`）。
   - **③ `Snowflake Cortex Analyst`（YAML 语义模型）**：通过声明式 YAML 定义维度、时间粒度与标准度量，原生继承 Snowflake RBAC/RLS，最适合核心财务/零售数仓运行在 Snowflake 内的企业（准确率 `93.4%`）。
   - **④ `#702` 跨源异构架构：`开源 MDL 语义层（WrenAI / Cube）+ Golden-SQL 向量库 + 16× H200 vLLM（Qwen2.5-Coder-32B / Llama-3.3-70B）`**：当企业数据分散在 Postgres、ClickHouse、Spark、Fabric 与 Snowflake 等多个异构引擎且并发 `>80 QPS` 时，采用统一建模定义语言（`MDL`）+ 自建 `16× H200` 推理池，实现跨库联邦问数（准确率 **`93.8%`**）。
2. **为什么语义层（MDL / Metric Views）能同时把准确率从 `54.2%` 拉升至 `93.8%`（`+39.6 pts`），并把 GPU 卡数砍掉 `-66.7%`（`48 → 16× H200`）？**
   - **Schema 瘦身 `-84.0%`（`24,000 → 3,840 Tokens`）**：不向 LLM 暴露底层 `800` 张物理宽表，而是由向量检索召回与当前问题最相关的 **`Top-12` 个认证业务视图/指标定义** + **`Top-5` 条经数据团队审计通过的 Golden SQL 历史问答对**，Prompt 长度从 `24,000` 词锐减至 **`3,840` 词**，使所需 `H200` 从 `48` 张降至 **`16` 张**，端到端 `P99` 问数延迟从 `4,850 ms` 压至 **`680 ms`**！
   - **零越权安全铁律（`0.0%` RLS 绕过）**：生成 SQL 后先经 **`SQLGlot` AST 语法树只读校验**（100% 物理拦截 `DROP / DELETE / UPDATE / GRANT` 及未授权系统表），再通过 **Entra ID / OAuth `On-Behalf-Of (OBO)` 令牌** 以当前提问者真实身份连接数仓，由数据库引擎强制执行行级安全策略（`RLS`）与动态列脱敏！
   - **3 年 TCO 净省**：相比方案 A（`48× H200` 裸塞 DDL，`$313.2万/3年`）净省 **`$2,087,808`**；相比方案 B（全员 `15,000` 人按 `$30/人/月` 买断商业 BI 插件，`$1,620.0万/3年`）净省 **`$15,156,096`（`-93.6%`）**！

![企业智能问数与 Text-to-SQL 四大平台选型与 MDL 语义层容量测算总结图](../../assets/svg/enterprise-conversational-bi-text2sql-fabric-genie-cortex-vllm-sizer-faq-summary.svg)

---

## 📊 四大智能问数平台横向选型矩阵与 15,000 用户 3 年 TCO 决算表

### 表 1：`Fabric Data Agent` vs. `Databricks Genie` vs. `Snowflake Cortex` vs. `开源 MDL + vLLM` 横向对比

| 选型维度 | `Microsoft Fabric Data Agent` / `Power BI Copilot` | `Databricks AI/BI Genie` | `Snowflake Cortex Analyst` | `#702` 跨源架构：`WrenAI/Cube MDL` + `16× H200 vLLM` |
| :--- | :--- | :--- | :--- | :--- |
| **语义层与指标口径载体** | Power BI 语义模型 (`DAX` 度量值 + 认证关系) | Unity Catalog `Metric Views` + 认证 SQL | 声明式 `YAML` 语义模型文件 | **跨库通用 `MDL` (Modeling Definition Language)** |
| **行级/列级权限 (`RLS/CLS`)** | 原生继承 Entra ID + Power BI `RLS/OLS` | 原生继承 Unity Catalog 行过滤与列掩码 | 原生继承 Snowflake 角色 `RBAC/RLS` | **网关 `OBO` 身份透传 + `Cube/数仓` 原生 `RLS`** |
| **认证指标集 SQL 准确率** | `93.2%` ✅ | `93.5%` ✅ | `93.4%` ✅ | **`93.8%` ✅（叠加 `Top-5 Golden SQL` 动态少样本）** |
| **计费模式与万人规模优势** | **按 `Fabric F64+` 容量池共享（免按人头费）** | 按 Databricks DBU / Serverless SQL 计费 | 按 Cortex 消息/Token + 仓库算力计费 | **`16× H200` 固定算力池无限席位共享** |
| **最佳适用企业画像** | **已标配 Power BI / M365 / Teams 的大中型企业** | **核心数据湖仓构建在 Databricks 上的企业** | **核心企业数仓运行在 Snowflake 上的企业** | **多云异构数据源（PG/CK/Spark/数仓混合）且 `>80 QPS`** |

### 表 2：`15,000` 业务用户（`800` 张表，峰值 `120 QPS`）三方案准确率、安全性与 3 年 TCO 对比

| 评估维度 | 方案 A：原始 `800` 表 DDL 暴力拼接 + 共享账号<br>(`48× H200` · `24,000 词/次`) | 方案 B：全员 `15,000` 人按席位买断商业 BI 插件<br>(`$30/人/月` · 90% 低频浪费) | 方案 C（`#702` 推荐）：`MDL 语义层 + Golden SQL + AST/RLS` + `16× H200` (或容量池) |
| :--- | :---: | :---: | :---: |
| **单次问数送入 LLM 的词数** | `24,000 Tokens` *(全量脏 DDL)* | `4,200 Tokens` | **`3,840 Tokens`（削减 `-84.0%` 无关表噪声）** |
| **复杂多表业务问数准确率** | `54.2%` ❌ *(连表与口径幻觉)* | `91.8%` ✅ | **`93.8%` ✅（提升 `+39.6 pts`）** |
| **跨部门行级权限 (`RLS`) 泄露风险** | **`14.5%` ❌ *(共享超级账号越权)* ** | `0.0%` ✅ | **`0.0%` ✅（`SQLGlot AST` 只读 + `OBO` 数据库原生 `RLS`）** |
| **端到端问数延迟 (`P99`)** | `4,850.0 ms` ❌ | `1,420.0 ms` | **`680.0 ms` ✅（提速 `7.13×`）** |
| **所需 `H200` 规模** | `48× H200` | `0` *(全员 SaaS 席位费)* | **`16× H200`（比方案 A 省卡 `-66.7%`）** |
| **3 年总拥有成本 (`3-Year TCO`)** | `$3,131,712` | `$16,200,000` (`$540万/年`) | **`$1,043,904`（比方案 A 省 `$208.8万`，比全员席位费省 `$1,515.6万`）** |

---

## ✅ 生产落地核对清单（Pre-Production Checklist for Architects）

- [ ] **先建语义层（Semantic Layer），再上 Text-to-SQL**：将企业核心 KPI（如 GMV、净留存率、毛利率）固化为语义层的认证度量（Certified Measures / MDL Views），禁止让 LLM 每次现场拼凑几十行算术公式。
- [ ] **强制执行 `SQLGlot AST` 语法树门禁 + 数据库连接级 `SET ROLE / OBO`**：严禁仅靠系统提示词“请只查询当前用户数据”来做权限控制；必须在数据库连接层传入当前登录用户的 Entra ID 身份令牌触发物理 RLS。
- [ ] **建立业务同义词词典与枚举值向量索引（Value Linking）**：对高频过滤字段（如门店名称、产品线代号、组织架构简称）建立轻量向量索引，在生成 SQL 前将用户口语“华东大区”精准映射为数据库枚举值 `'EAST_CN_01'`。
