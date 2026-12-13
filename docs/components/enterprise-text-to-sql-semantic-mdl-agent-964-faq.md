# 企业级 Text-to-SQL、智能 BI 与数据仓库自治分析智能体（`Fabric Data Agent` vs. `Databricks Genie` vs. `Snowflake Cortex` vs. `自建 Semantic MDL`）选型精算指南（`#964`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-text-to-sql-semantic-mdl-agent-964-faq.en.md`)](enterprise-text-to-sql-semantic-mdl-agent-964-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#579`)**: **[打开 800 表数据湖 DDL 瘦身计算器、Fabric vs Databricks vs Snowflake vs 自建矩阵与 SQL AST 门禁沙盘](../h5/text-to-sql-semantic-mdl-agent-964-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-text-to-sql-semantic-mdl-agent-964-sizer.html](../reports/enterprise-text-to-sql-semantic-mdl-agent-964-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-text-to-sql-semantic-mdl-agent-964-cards.html](../reports/enterprise-text-to-sql-semantic-mdl-agent-964-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [企业级多智能体协议与 Tool RAG (`#956`)](enterprise-mcp-a2a-tool-rag-obo-governance-956-faq.md) · [企业级 RAG 2.0 选型 (`#950`)](enterprise-milestone-950-rag20-platform-40round-atlas-faq.md)

![Enterprise Text-to-SQL & Semantic MDL Agent Summary](../../assets/svg/enterprise-text-to-sql-semantic-mdl-agent-964-faq-summary.svg)

---

## 📌 一、一页纸核心结论速览（Executive Summary）

当企业试图让高管与业务运营通过自然语言直接查询内部 **`800+` 张核心数仓表（ERP 财务、CRM 销售、供应链库存）** 时，若直接把裸物理表的 `CREATE TABLE` DDL 塞进大模型让它写 SQL，上线第一周就会遭遇两大溃败：
1. **“全量物理表 DDL 暴塞”导致每轮消耗 `64,000` 个输入 Token，且执行准确率跌至 `58.2%`**：
   - 800 张物理表（每表 40 个缩写字段如 `f_ord_amt_excl_tax_v2`）全量塞入高达 **`64,000` Token**，不仅把 `TTFT` 拉高到 `2,800 ms`、烧掉 **`40× H200 ($2.88M)`**，更可怕的是大模型根本不知道公司内部“净毛利率”到底该除哪个分母、哪些历史废弃表不能连，写出的多表 `JOIN` 出现笛卡尔积放大（Fan-out Trap），财务对账准确率仅 **`58.2%`**！
2. **缺乏只读语法树（`SQL AST`）与行级权限（`RLS`）强门禁，引发慢查询拖垮生产数仓或越权查全公司流水**！

**三大黄金选型与定容铁律（将 SQL 执行准确率从 `58.2%` 拉升至 `92.6%`，集群从 `40× H200` 压至 `12× H200`，3 年净省 `$2.02M / -70.0%`）**：
1. **严禁让大模型直接面对裸物理表：中间必须隔一层“统一语义层（`Governed Semantic Layer / MDL`）”**：
   - 将多表关联路径（Verified Joins）、口径计算公式（如净收入、复购率）固化在 **`Power BI Semantic Model / Databricks Unity Catalog Metric Views / Snowflake Semantic YAML / 开源 WrenAI MDL`** 中，让大模型只做“指标与维度筛选”，彻底杜绝口径幻觉！
2. **“向量列检索 + 外键连通斯坦纳树子图召回（`Top-10 FK Subgraph Retrieval`）”砍掉 `95.0%` DDL Token（`64,000 ➔ 3,200` Token）**：
   - 先用向量检索召回与用户问题相关的候选列，再在数据血缘图上自动补齐连接这些表所需的 **最小外键桥接表（组装成 `Top-10` 连通子图，仅 `3,200` Token）**，并附带分类型字段的 `Top-5` 真实枚举值（防止把 `'华东区'` 写成 `'East'`）！
3. **执行前强制过 `sqlglot AST` 只读校验 + 自动注入租户/部门 `WHERE` 行级过滤（`RLS`）+ 数仓 `EXPLAIN` 成本预估闭环**！

| 评估指标（`800` 张企业数仓表 · 全员自助 BI 问答） | ⛔ 裸物理表 `800` 个 DDL 全量塞入 Prompt | ⚠️ 仅用向量检索孤立召回 `Top-5` 表（丢失中间桥接关联表） | ✅ 统一语义层 `MDL` + `Top-10` 外键连通子图召回 + `EXPLAIN` 自愈 (`12×H200`) | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **每轮注入的 Schema DDL Token 数量** | **`64,000 Tokens/轮`** | `2,000 Tokens/轮`（但缺中间表无法写 JOIN） | **`3,200 Tokens/轮`（暴降 `-95.0%`，含语义指标与枚举示例）** | **砍掉 `95%` 无关表噪音** |
| **复杂多表关联与财务口径准确率 (`Execution Accuracy`)** | `58.2%`（口径靠猜、同名字段连错） | `71.4%` | **`92.6%`（提升 `+34.4 pts`，语义层锁死口径 + `EXPLAIN` 语法自纠错）** | **达到生产级财务/运营可用水准** |
| **首字响应延迟 (`P95 TTFT`)** | `2,800 ms` | `290 ms` | **`310 ms`（快 `9.0×`）** | **交互式秒级出图表** |
| **所需 GPU 总规模与 3 年总 TCO** | `40× H200`（**`$2.88M`**） | `12× H200`（`$0.86M`） | **`12× H200`（`$0.86M`）** | **3 年净省 `$2.02M (-70.0%)`** |

---

## ⚖️ 二、四大企业级数据智能体（Data Agent / Text-to-SQL）平台横向选型矩阵（4-Platform Matrix）

| 评估维度 | **`Microsoft Fabric Data Agent (结合 Power BI 语义模型)`** | **`Databricks AI/BI Genie (结合 Unity Catalog)`** | **`Snowflake Cortex Analyst (结合 Semantic YAML)`** | **自建开源栈 (`WrenAI / Vanna + SGLang 32B/70B`)** |
| :--- | :--- | :--- | :--- | :--- |
| **核心语义层底座** | **直接复用企业现存 `Power BI Semantic Model / DAX 度量值`** | **Unity Catalog 表注释、PK/FK 约束与 Certified Metric Views** | 声明式 `Semantic Model YAML`（定义 Verified Queries 与逻辑指标） | 开源 **`MDL (Modeling Definition Language)` + DuckDB/Trino 联邦引擎** |
| **行级/列级数据权限 (`RLS / CLS`)** | **⭐⭐⭐⭐⭐ 原生继承 Entra ID + OneLake / Power BI RLS** | **⭐⭐⭐⭐⭐ 原生继承 Unity Catalog 行列掩码** | **⭐⭐⭐⭐⭐ 原生继承 Snowflake RBAC Role** | ⭐⭐⭐⭐（需在网关通过 `sqlglot AST` 动态改写注入 `WHERE`） |
| **架构师首选适用场景** | **已使用 Microsoft Fabric / Power BI 的企业零改造上马首选** | **湖仓一体（Lakehouse）主力在 Databricks 上的数据工程团队** | **核心数仓构建在 Snowflake 上的跨国零售/金融企业** | **多异构数据源（MySQL+ClickHouse+Oracle）或纯内网私有化部署** |

---

## 🏗️ 三、语义层 `MDL` + `Top-10` 外键连通子图 + `sqlglot AST` 安全门禁参考架构（Reference Architecture）

```mermaid
flowchart LR
    User["业务人员提问:<br/>'上季度华东区高毛利品类净退货率是多少?'"] --> Subgraph["1. 语义层与外键子图检索器 (<12ms)<br/>① 匹配 MDL 黄金指标: '净退货率' 标准公式<br/>② 向量召回候选表 + 图算法补齐最小外键桥接表 (Top-10 表 = 3,200 tok)<br/>③ 注入分类型字段真实枚举值 ('华东大区')"]

    Subgraph --> LLM["2. SGLang SQL 生成池 (12× H200 · Qwen2.5-Coder-32B/DeepSeek)<br/>静态 MDL 核心字典命中 Radix 缓存 · XGrammar 约束合法 SQL 语法"]

    LLM --> Gate["3. sqlglot AST 安全与自愈沙箱<br/>① 强制校验只读 SELECT (拦截 DROP/UPDATE)<br/>② 自动改写 AST 注入当前用户 RLS 部门过滤条件<br/>③ 下发数仓 EXPLAIN 预检: 若报错列名不存在则自动触发 1 次自愈重写!"]

    Gate ==>|"准确率 92.6% · 秒级出图"| DW["4. 企业数仓 / 湖仓执行 (Fabric / Databricks / ClickHouse)"]
```

---

## ✅ 四、上线前核对清单（Pre-Production Checklist）

- [ ] **先把高频核心业务指标（前 50 个黄金 KPI）沉淀进语义层（`Power BI Semantic Model / Unity Catalog / MDL`）**，严禁让大模型在每次提问时现场去猜“毛利率要不要扣运费”；
- [ ] **为所有枚举型字符串列（省份、产品线、订单状态）建立低基数取值向量索引（`Cell Value Index`）**，在 Prompt 中展示匹配的真实数据库枚举值；
- [ ] **所有生成的 SQL 在真正执行前必须过 `sqlglot` 抽象语法树解析器**：强制剥离多语句执行（防 `; DROP TABLE`）、强制注入 `LIMIT 1000` 与数仓超时阈值（`statement_timeout = 10s`），防慢 SQL 拖死生产库。
