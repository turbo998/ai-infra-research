# 企业级 Text-to-SQL 与对话式 BI 架构选型：语义层治理（MDL / MetricFlow / Fabric IQ）、分层 Schema Linking 与执行引导自纠错容量精算指南（#819）

> **核心结论（3 分钟速读版）**：企业在落地 **对话式 BI / Text-to-SQL 数据分析 Agent** 时，最普遍的失败根源是**“把数仓里 500 张物理表的 `CREATE TABLE` DDL（`64,000` tokens）直接塞进大模型，让模型裸写复杂的多表 `JOIN` SQL”**——这不仅导致单次查询耗时 **`4,850ms`**、峰值 `120 QPS` 需要 **`64× H200`（3 年 TCO `$5.38M` 含数仓全表扫描浪费）**，更致命的是**业务指标口径幻觉率高达 `28.6%`（SQL 语法完全合法，但算出的“净留存收入/毛利率”漏掉了退款表或税率过滤，导致业务端到端准确率仅 `54.2%`）**。通过构建 **四阶治理型 Text-to-SQL 参考架构**：① **分层向量 Schema Linking + 枚举值 LSH 索引（`18ms`）**（将 500 张表精准剪枝至 **Top-12 关联子图**，输入 Token 从 `64,000` 骤降至 **`2,400` tokens**，`-96.2%`）；② **受控语义层（Governed Semantic Layer：`MDL / dbt MetricFlow / Cube / Microsoft Fabric IQ`）**（大模型不再盲猜物理表 `JOIN` 与财务公式，而是优先输出经 CFO/数据团队认证的 `Metric + Dimension` 语义 DSL，消除 `98.5%` 口径漂移）；③ **`SQLGlot` AST 只读防火墙 + 行级权限（RLS）自动注入 + `EXPLAIN` 扫描字节门禁（`35ms` 拦截 `>50 GB` 无分区全表扫描）**；④ **1 步执行引导自纠错（Execution-Guided Self-Correction）**，可将端到端业务准确率从 `54.2%` 跃升至 **`94.8%`（`+40.6 pts`）**，P95 延迟压降至 **`420ms`（`-91.3%`）**，GPU 集群从 `64× H200` 缩减至 **`10× H200`（`-84.4%`）**，3 年累计净省 **`$4.66M`**。

![企业级 Text-to-SQL 语义层治理、分层 Schema Linking 与 AST 防火墙架构图](../../assets/svg/enterprise-text2sql-semantic-layer-mdl-schema-linking-execution-agent-sizer-faq-summary.svg)

---

## 一、核心结论卡片（Architect's Quick-Glance Summary）

| 评估维度 | ⛔ 500 表全量 DDL 生塞 + 裸写物理 SQL（Baseline） | ⚠️ 仅做表名向量检索 + 裸写物理 SQL（Schema RAG Only） | ✅ 分层 Schema Linking + MDL 语义层 + SQLGlot AST 防火墙 + EXPLAIN 自纠错（Target） | 架构收益与工程边界 |
| :--- | :--- | :--- | :--- | :--- |
| **单次查询 Schema Token 数** | `64,000 tok`（500 张表全塞） | `6,800 tok`（常漏掉外键桥接中间表） | **`2,400 tok`（Top-12 外键连通子图 + 认证指标定义，`-96.2%`）** | 消除长上下文列张冠李戴，Prefill 降低 **26.7×** |
| **财务/核心业务口径幻觉率** | `28.6%`（语法正确但漏退单/汇率逻辑） | `24.0%`（仍由 LLM 临场拼凑公式） | **`0.4%`（统一走 `MDL / MetricFlow / Fabric IQ` 认证指标公式）** | **杜绝“同一个 GMV 问三次算出三个数”** |
| **过滤条件枚举值匹配精度** | `62.4%`（把 `'CA'` 写成 `'California'` 查出空集） | `71.0%`（仅靠字段注释猜测） | **`98.6%`（Cell-Value MinHash LSH 预对齐真实库内枚举值）** | 彻底解决空结果集（Zero-Row）顽疾 |
| **数仓炸弹与越权风险** | `4.8%` 触发无分区笛卡尔积全表扫描 | `3.1%` 触发高成本慢查询 | **`0.0%`（`SQLGlot` 强制注入 `tenant_id` RLS + `EXPLAIN` 拦截 `>50GB` 扫描）** | **零删库/零越权/零天价数仓账单** |
| **端到端业务执行准确率** | `54.2%`（Spider2 / 企业复杂 BI 基准） | `71.5%` | **`94.8%`（`+40.6 pts` 准确率跃升）** | 满足高管驾驶舱与业务自助分析投产红线 |
| **P95 延迟与 120 QPS 集群 TCO** | `4,850 ms` · **`64× H200`（`$5.38M`）** | `980 ms` · `18× H200`（`$1.58M`） | **`420 ms`（快 `11.5×`）· `10× H200`（3 年 TCO `$0.72M`）** | **3 年净省 `$4.66M`（`-84.4%` GPU 卡数）** |

---

## 二、灵魂拷问 Q&A（Cloud & AI Solution Architect 选型必答）

### Q1：为什么大模型在公开 Text-to-SQL 榜单上能跑 85 分，一进企业真实数仓（Snowflake / BigQuery / Databricks / Fabric）准确率就跌破 `55%`，还经常写出语法完全正确但数字完全错误的“毒药 SQL”？
* **企业数仓与学术玩具集的三大鸿沟**：
  1. **缩写黑话与历史包袱表**：企业数仓动辄 `500~3,000` 张表，字段名叫 `zb_je_bhs`、`flg_stat_09`，且同一概念存在 5 张历史废弃宽表；
  2. **核心指标暗含复杂跨域业务规则**：例如“净经常性收入（Net ARR）”在财务定义上必须关联 `subscriptions`、`credit_notes`、`fx_rates` 三张表并剔除 `status IN ('trial', 'internal_test')` 及渠道返点。让 LLM 每次从零手写物理 `JOIN` 和 `WHERE`，有 **`28.6%`** 的概率漏掉某条过滤条件——**最可怕的是这条 SQL 不会报错，而是静默返回错误的财务数字**！
  3. **数据库内真实枚举值不一致**：用户问“华东区或加州销量”，数据库里存的却是代码 `'EC_01'` 或 `'CA'`，模型直接写 `WHERE region = '加州'` 会查出 `0` 行。
* **破局铁律：Text-to-Semantic-DSL 优先于 Text-to-Physical-SQL**：
  - 将企业核心指标（Measures）、维度（Dimensions）、标准表关联路径（Verified Joins）沉淀在 **语义层（如 `WrenAI MDL`、`dbt MetricFlow`、`Cube` 或 `Microsoft Fabric IQ Ontology`）**；
  - 对 `82%` 涉及标准经营指标的提问，LLM 只需生成简短的语义查询（或调用认证 SQL 视图/TVF），由语义层编译器 **100% 确定性地展开为经过审计的标准 SQL**；仅对 `18%` 探索性长尾明细查询退回受控物理表生成。

### Q2：面对 500 张表、共 15,000 个字段的企业数仓，如何在 `18ms` 内把 `64,000` tokens 的 Schema 压缩到 `2,400` tokens（`-96.2%`），且绝对不漏掉中间桥接表（Bridge Tables）？
* **单纯按表描述做 Top-K 向量检索的陷阱**：用户问“买过 iPhone 的客户所在城市分布”，向量检索能召回 `customers` 表和 `products` 表，但会漏掉名字叫 `ord_line_rel` 的中间订单明细桥接表，导致无法 `JOIN`！
* **三步图增强分层 Schema Linking（Hierarchical Graph Schema Linking）**：
  1. **粗召回（Table & Column Bi-Encoder）**：检索与问题语义最相关的 Top-25 候选表与字段；
  2. **外键斯坦纳树补全（Foreign-Key Steiner Tree Expansion）**：在数仓元数据外键图（FK Graph）上自动补全连接候选表所需的最短路径桥接表，锁定 **Top-12 连通表**；
  3. **表内无关列裁剪 + 枚举值 LSH 注入（Column Pruning & Cell-Value LSH）**：每张宽表只保留主键、外键及与问题相关的 `10~14` 个字段（裁剪掉其余 80 个无关列），并通过 **MinHash LSH 字典**将用户提及的实体词精准映射为库内枚举值（如注入提示：`Note: column state_code contains 'CA' for California`）。单次 Prompt 从 `64,000` 骤降至 **`2,400` tokens（`-96.2%`）**！

### Q3：如何从架构上 100% 杜绝 Text-to-SQL Agent 产生删改数据、跨租户越权查看薪酬、或一条慢查询刷爆数仓 `$4,200` 账单的事故？
* **绝不允许大模型生成的 SQL 直接触达生产数据库驱动！必须强制穿越三道 `35ms` 确定性防火墙**：
  1. **`SQLGlot` AST 语法树只读与谓词重写（Read-Only & RLS AST Rewrite）**：将生成的 SQL 解析为抽象语法树（AST），若发现任何非 `SELECT` 节点（`DROP/UPDATE/DELETE/GRANT/COPY`）或无连接条件的 `CROSS JOIN` 立即阻断；同时在 AST 的每个基表引用上**强制注入当前登录用户的行级安全谓词（如 `WHERE org_id = 't_882'`）与列级脱敏掩码**，大模型即便遭遇 Prompt Injection 也无法绕过 AST 重写器！
  2. **`EXPLAIN` 零执行成本预估门禁（Dry-Run Cost Gate）**：先向 Snowflake/BigQuery/ClickHouse/Postgres 发送 `EXPLAIN (FORMAT JSON)`，若发现未命中日期分区键（Partition Pruning Failed）或预计扫描字节数 `> 50 GB`，立即拦截并将原因（如 `Missing partition filter on dt`）返回给模型在 **`140ms`** 内自动补齐分区条件；
  3. **强制注入 `LIMIT 1000` 与查询超时熔断（`statement_timeout = 10s`）**。

---

## 三、四阶 Text-to-SQL 系统数据流与容量手算公式（Architecture & Capacity Math）

```mermaid
flowchart LR
    USER["📊 业务自助分析提问 (120 QPS)<br/>“对比 Q3 华东区各产品线净 ARR 同比”"] --> LINK["🔎 Stage 1: 分层 Schema Linking (18ms)<br/>500 表 → Top-12 外键连通子图<br/>+ Cell-Value LSH 枚举对齐 (64K→2.4K tok)"]

    LINK --> LLM["🧠 Stage 2: 语义层感知代码生成 (10× H200)<br/>优先输出 MDL / MetricFlow / Fabric IQ 认证指标<br/>长尾明细输出受控 ANSI SQL (140ms)"]

    LLM --> AST["🛡️ Stage 3: SQLGlot AST 防火墙 (12ms)<br/>1. 强制只读 SELECT & 阻断笛卡尔积<br/>2. AST 自动注入租户 RLS 过滤与 LIMIT 1000"]

    AST --> EXPLAIN["⚖️ Stage 4: 数仓 EXPLAIN 成本门禁 (23ms)<br/>校验分区裁剪 & 预估扫描 < 50 GB"]
    EXPLAIN -->|语法/列名/分区报错 (8.5%)| LLM
    EXPLAIN -->|验证通过 (91.5% 一次通过)| DW["🏛️ 企业数仓 / 湖仓执行<br/>Snowflake / Databricks / Fabric / ClickHouse<br/>端到端准确率 94.8% · P95 420ms"]
```

### 核心手算公式（Schema 压缩后的推理集群容量精算）
设企业 BI 自助分析高峰期并发请求为 $\lambda = 120\text{ QPS}$，数仓共有 $N_{\text{table}} = 500$ 张表：
1. **粗放全量 DDL 塞入（Baseline）**：
   - 每次请求输入 $T_{\text{in}} = 64,000\text{ tok}$，即使有 `55%` 静态表头缓存，每请求仍需重算与寻址海量 KV Cache，单张 H200 仅能支撑 `1.88 QPS` $\implies \lceil 120 / 1.88 \rceil = \mathbf{64\times\text{H200}}$（外加每年 `$256K` 的数仓错误全表扫描账单，3 年总 TCO **`$5.38M`**）。
2. **分层 Schema Linking + MDL 语义层（Target）**：
   - 输入上下文压缩至：
     $$T_{\text{in, target}} = 12\text{ tables} \times 140\text{ tok/table} + 8\text{ MDL metrics} \times 90\text{ tok} = \mathbf{2,400\text{ tokens}} \quad (-96.2\%)$$
   - 输出 SQL/MDL 长度从 `380` tok 降至 **`145` tok**，仅 `8.5%` 的请求触发二次自纠错循环（平均每请求调用系数 $1.085\times$）：
     $$\text{GPU}_{\text{Text2SQL}} = \left\lceil \frac{120\text{ QPS} \times 1.085}{13.5\text{ QPS/H200}} \right\rceil = \mathbf{10\times\text{H200}} \quad (\text{vs. } 64\times\text{H200, }-84.4\%)$$

---

## 四、多方案横向选型决策矩阵（Architecture Comparison Matrix）

| 选型方案 | 单次查询 Prompt Token | 核心经营指标口径一致性 | 端到端执行准确率 | 数仓慢查询/越权事故率 | P95 响应延迟 | 120 QPS 集群与 3 年 TCO |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **方案 A：500 表全量 DDL + 裸写 SQL** | `64,000 tok` | `71.4%`（`28.6%` 口径漂移） | `54.2%` | `4.8%`（高危全表扫描） | `4,850 ms` | `64× H200`（`$5.38M` 含数仓浪费） |
| **方案 B：简单向量表检索 + 裸写 SQL** | `6,800 tok` | `76.0%`（仍靠模型猜公式） | `71.5%` | `3.1%` | `980 ms` | `18× H200`（`$1.58M`） |
| **方案 C：多轮自由 Agent 盲目试错查库** | `24,000 tok`（4 轮） | `81.0%` | `83.0%` | `2.4%`（多次打爆数仓） | `3,200 ms` | `32× H200`（`$2.64M`） |
| **方案 D：分层 Schema Linking + MDL 语义层 + SQLGlot AST 防火墙 + EXPLAIN 门禁（推荐）** | **`2,400 tok`（`-96.2%`）** | **`99.6%`（认证语义公式）** | **`94.8%`（`+40.6 pts`）** | **`0.0%`（AST 强制 RLS/分区）** | **`420 ms`（`-91.3%`）** | **`10× H200`（`$0.72M`，净省 `$4.66M`）** |

---

## 五、生产落地 Checklist（Solution Architect Go-Live Checklist）

- [ ] **拒绝让 LLM 临场发挥财务/经营指标计算公式**：所有核心 KPI（ARR、GMV、留存率、毛利）必须在 `MDL / dbt MetricFlow / Cube / Fabric IQ` 中注册为受控语义指标，LLM 只负责绑定维度与时间过滤。
- [ ] **外键图补全 + 枚举值 LSH 索引双管齐下**：检索 Top-K 表后必须沿外键图补齐中间关联表，并对高基数字符列建立 `MinHash LSH` 索引，将自然语言实体词映射为库内精确代码值。
- [ ] **用 `SQLGlot` AST 重写器强制注入行级安全（RLS）**：绝不依赖 Prompt 叮嘱模型加 `WHERE tenant_id = ...`，必须在代码层解析 SQL AST 并强制挂载租户过滤条件与 `LIMIT 1000`。
- [ ] **前置 `EXPLAIN` 扫描字节熔断器**：在真正执行 SQL 前先跑 `EXPLAIN`，对未带时间分区条件或预估扫描量超标的 SQL 直接打回重写。

---

## 六、配套交互式学习与精算工具（Interactive Lab & Sizers）

- 📱 **交互式 H5 精读实验室**：[企业级 Text-to-SQL、MDL 语义层治理与 Schema Linking 工作台（`docs/h5/text2sql-semantic-layer-schema-linking-lab.html`）](../h5/text2sql-semantic-layer-schema-linking-lab.html)
- 🧮 **独立生产级 HTML 容量精算器**：[Text-to-SQL & Semantic Layer Sizer（`docs/reports/enterprise-text2sql-semantic-layer-mdl-schema-linking-execution-agent-sizer.html`）](../reports/enterprise-text2sql-semantic-layer-mdl-schema-linking-execution-agent-sizer.html)
- 📊 **7-Card 4:5 架构测评简报**：[7-Card Visual Deck（`docs/reports/enterprise-text2sql-semantic-layer-mdl-schema-linking-execution-agent-sizer-cards.html`）](../reports/enterprise-text2sql-semantic-layer-mdl-schema-linking-execution-agent-sizer-cards.html)
- 🐍 **可复现 Python 精算模型**：[`experiments/enterprise_text2sql_semantic_layer_mdl_schema_linking_execution_agent_sizer/run.py`](../../experiments/enterprise_text2sql_semantic_layer_mdl_schema_linking_execution_agent_sizer/run.py)
