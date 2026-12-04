# 企业级对话式数据分析与智能问数平台（`Conversational BI & Text-to-SQL`）选型指南：`Fabric Data Agent / Databricks Genie / Snowflake Cortex` vs. `统一语义层 MDL + 2×L40S 表剪枝 + 12×H200 SQL Agent`容量手算（`#761`）

> **Language / 语言**: **简体中文** | [English](./enterprise-conversational-bi-text2sql-semantic-mdl-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/conversational-bi-text2sql-semantic-mdl-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-conversational-bi-text2sql-semantic-mdl-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-conversational-bi-text2sql-semantic-mdl-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_conversational_bi_text2sql_semantic_mdl_sizer/run.py)

![Enterprise Conversational BI & Text-to-SQL Semantic MDL Sizer Summary](../../assets/svg/enterprise-conversational-bi-text2sql-semantic-mdl-sizer-faq-summary.svg)

---

## 📌 一、3 分钟核心结论卡片（Executive Summary for Cloud & AI Solution Architects）

当企业为 **`8,000` 名业务分析师、财务、销售与运营人员** 建设集团级“对话式智能问数平台（`Conversational BI / Text-to-SQL`，峰值 **`160 QPS`**，底层湖仓包含 **`2,400` 张业务表、`45,000` 个字段**）”时，架构师面临的核心痛点是：**为什么直接把数仓表的 `CREATE TABLE` DDL 喂给大模型写 SQL，不仅单次 Prompt 高达 `48,000` Tokens（烧掉 `64× H200`），而且执行准确率只有 `58.4%`、不同人问同一个“净毛利率”能算出三种不同结果？**

1. **直接对物理裸表写 SQL（Raw Table Text-to-SQL）的三大死穴**：
   - **死穴 ①（DDL 上下文爆炸与同名字段幻觉）**：将上千张表的 DDL 塞入上下文，单请求消耗 `48,000` Input Tokens；当 `20` 张表同时包含 `amount`、`status`、`org_id` 字段时，大模型极易张冠李戴或漏写 `JOIN` 过滤条件（准确率仅 `58.4%`）。
   - **死穴 ②（缺乏指标语义层导致口径漂移）**：物理表中并不直接存储“复购率”、“经调整 EBITDA”或“有效 ARR”的计算公式；让 LLM 现场自由发挥写聚合公式，必然违反集团财务准则。
   - **死穴 ③（笛卡尔积慢查询与越权访问）**：若用共享 Service Principal 账号执行未校验的生成 SQL，一不小心就会扫穿百亿行事实表，或让普通区域销售查出全集团高管薪资。
2. **破局黄金架构：统一指标语义层（`MetricFlow / Cube / WrenAI MDL`）+ 两阶段外键图 Schema 剪枝（`2× L40S` 将 `2,400` 表浓缩至 `Top-10` 表 = `1,600` Tokens）+ `12× H200`（`XGrammar` AST 语法强约束 + `EXPLAIN` 成本门禁 + `Entra ID OBO` 行级权限下推）！**
   - **语义层口径锁死**：将集团官方认证的 `600` 个核心业务指标与表间合法 `JOIN` 拓扑固化为 **建模定义语言（`MDL`）**，大模型优先生成语义指标查询（或引用预审核 `Golden SQL` 视图），由确定性编译器展开为物理 SQL（**`0.0%` 财务公式口径漂移**）；
   - **两级 Schema 剪枝（`-96.7%` Prompt Tokens）**：`2× NVIDIA L40S` 运行向量召回 + 外键连通子图扩展 + 精排，在 `11 ms` 内从 `2,400` 张表中精准锁定当前问题所需的 **`10` 张关联表与枚举值字典（仅 `1,600` Tokens）**；
   - **端到端收益**：将 SQL 一次执行准确率从 `58.4%` 推升至 **`95.4%`**，端到端 `P99 E2EL` 从 `8.40 s` 压至 **`1.85 s`（快 `4.54×`）**，GPU 集群从 `64× H200` 骤降至 **`2× L40S + 12× H200`（省卡 `-81.2%`）**，3 年全栈总 TCO（含语义层与治理）仅 **`$1,624,000`（比全员买断商业 BI Copilot 席位/CU 的 `$864.0万` 净省 `$7,016,000 / -81.2%`）**！

```mermaid
flowchart LR
    Biz["8,000 名业务/财务人员 · 160 QPS\n(底层湖仓 2,400 张表 · 45,000 列)"] --> OBO["Entra ID OBO 身份透传\n绑定用户行级/列级安全策略 (RLS/CLS)"]
    OBO --> Prune["Stage 1: 两阶段 Schema 剪枝 (2× L40S)\n• 向量检索 + 外键连通图扩展 + Rerank\n• 2,400 表 ➔ Top-10 表 + 枚举值 (48K -> 1.6K Tok)"]
    Prune --> Agent["Stage 2: 语义 SQL 生成池 (12× H200)\n• 对齐统一语义层 (Cube/MetricFlow MDL)\n• XGrammar 锁死 SQL 语法树與合法列名"]
    Agent --> Gate["Stage 3: 确定性 EXPLAIN 成本与安全门禁\n• 拦截全表笛卡尔积 + 自动修正语法报错\n• 执行准确率 95.4% · P99 1.85s · 3年省 $702万"]
```

---

## 🔍 二、架构师灵魂拷问 Q&A（主流云数仓 AI 选型横评与准确率乘法公式）

### Q1：`Microsoft Fabric Data Agent`、`Databricks AI/BI Genie`、`Snowflake Cortex Analyst` 与 `开源 MDL 语义层 + 自建 vLLM/SGLang` 四大方案该如何选型？

| 评估维度 | 1. `Microsoft Fabric Data Agent`<br>(`OneLake + Power BI Semantic Model`) | 2. `Databricks AI/BI Genie`<br>(`Unity Catalog + Lakehouse`) | 3. `Snowflake Cortex Analyst`<br>(`Semantic YAML + Snowflake`) | 4. `#761` 跨仓混合架构<br>**(`Cube/MetricFlow MDL + 2×L40S + 12×H200`)** |
| :--- | :--- | :--- | :--- | :--- |
| **语义模型与指标锁死机制** | 原生复用 **Power BI DAX / Semantic Model** 与 `OneLake` 元数据 | 依赖 `Unity Catalog` 表注释、主键外键约束与认证 SQL 样例 | 需编写专用 `Semantic Model YAML` 文件存放在 Stage 中 | **开放 `MDL / MetricFlow`**，一套语义定义同时编译至 `Fabric / Databricks / Snowflake / ClickHouse / PG` |
| **行级/列级权限透传 (`RLS/CLS`)** | **原生 `Entra ID` 直通 `OneLake / Power BI RLS`** | 原生遵循 `Unity Catalog` 行列掩码策略 | 遵循 Snowflake RBAC 角色权限 | **网关层强制 `Entra OBO` 令牌交换下推至各引擎原生 RLS** |
| **计费模式与 `8,000` 人 3 年成本** | 共享 `Fabric F64–F256 Capacity CU`（已有大 F SKU 客户边际成本低） | 消耗 `DBU` + Serverless SQL Warehouse 算力 | 按 Cortex 消息/Token 消耗 `Snowflake Credits`（高频问答昂贵） | **仅需 `2× L40S + 12× H200`（3 年 `$162.4万`，无限席位零按次税！）** |
| **最佳适用定位** | **已重度采用 Power BI 与 Microsoft Fabric 的企业首选** | **核心数据全部在 Databricks Unity Catalog 的团队** | **纯 Snowflake 单一栈且席位较少的团队** | **跨多源异构数仓（`Fabric + Databricks + PG/Oracle`）、千人高频问数与强控成本首选** |

---

### Q2：如何用数学公式拆解智能问数从 `58.4%` 提升至 `95.4%` 的三重工程乘数？

端到端智能问数准确率由三个条件概率连乘决定：
$$\text{Acc}_{\text{Text2SQL}} = P_{\text{schema\_recall}} \times P_{\text{metric\_parity}} \times P_{\text{syntax\_valid}}$$
1. **表与字段召回率 $P_{\text{schema\_recall}}$（`78.0% → 99.1%`）**：用 `2× L40S` 对表注释、业务同义词与主外键图做两级检索，只将 `Top-10` 相关表（`1,600` Tokens）喂给模型，消除 `48K` 冗余 DDL 的注意力稀释；
2. **业务指标口径一致率 $P_{\text{metric\_parity}}$（`76.5% → 96.3%`）**：禁止模型裸写复杂财务聚合公式，强制引用 `MDL` 语义层预定义的度量（Measure）与维度（Dimension）；
3. **语法与列名有效率 $P_{\text{syntax\_valid}}$（`97.8% → 100.0%`）**：用 `XGrammar` 将当前 `Top-10` 表的合法表名、列名与目标方言（T-SQL / Spark SQL / Postgres）编译为上下文无关文法（CFG），并在执行前跑 `EXPLAIN` 预检。

---

## 📊 三、`8,000` 人（`160 QPS`）企业智能问数平台四种建设方案 3 年 TCO 决算矩阵

| 评估维度 | 方案 1：全员采购商业云数仓按次/按席位 AI<br>(`8,000` 席位 + 高频 Credits) | 方案 2：自建直连裸表 `Text-to-SQL`<br>(`64× H200` 塞 `48K` 原始 DDL) | 方案 3：自建基础向量选表 + 无语义层<br>(`24× H200` · 口径仍易漂移) | 方案 4（`#761` 推荐）：统一语义层 `MDL`<br>**+ `2×L40S` 表剪枝 + `12×H200` (`XGrammar` + `OBO`)** |
| :--- | :---: | :---: | :---: | :---: |
| **单次查询输入 DDL Token 数** | 云端内部裁剪 | `48,000 Tok / req` ❌ | `3,200 Tok / req` | **`1,600 Tok / req` (`-96.7%`)** |
| **硬件配置规模** | 云端 Credits / CU | `64× H200` (`8`台) | `24× H200` (`3`台) | **`2× L40S + 12× H200`（省卡 `-81.2%`）** |
| **端到端查询响应 `P99 E2EL`** | `3.20 s` | `8.40 s` ❌ *(长 Prefill)* | `2.65 s` | **`1.85 s` ✅（提速 `4.54×`）** |
| **复杂跨表业务指标执行准确率** | `88.5%` | `58.4%` ❌ *(口径与JOIN错)* | `79.6%` ⚠️ | **`95.4%` ✅（`MDL` 锁死指标 + `XGrammar`）** |
| **越权访问与慢 SQL 炸库事故率** | `0.0%` *(原生 RLS)* | `4.2%` ❌ *(超管裸连)* | `1.8%` ❌ | **`0.0%` ✅（`Entra OBO RLS` + `EXPLAIN` 门禁）** |
| **3 年全栈总成本 (`3-Year TCO`)** | `$8,640,000` | `$4,175,616` | `$1,565,856` | **`$1,624,000`（比商业云席位净省 `$701.6万 / -81.2%`）** |

---

## ✅ 四、生产落地核对清单（Pre-Production Checklist）

- [ ] **先建指标语义层（`Power BI Semantic Model / Cube / MetricFlow MDL`），再上 Text-to-SQL**：严禁让大模型在没有业务字典与口径定义的情况下直连数仓物理裸表猜公式。
- [ ] **实施外键连通图感知的两阶段 Schema 剪枝（`2,400 表 → Top-10 表`）**：确保表剪枝时自动带上中间关联桥接表（Bridge Tables）。
- [ ] **强制开启 `Entra ID OBO` 用户身份透传与 `EXPLAIN` 扫描字节数上限门禁（如拦截单次扫描 `>50 GB` 的未分区慢查询）**。
