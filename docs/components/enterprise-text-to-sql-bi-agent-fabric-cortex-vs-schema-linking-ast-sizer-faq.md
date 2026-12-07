# 企业级 BI 问数（Text-to-SQL / Data Agent）与数据仓库智能分析平台选型指南：Microsoft Fabric Data Agent / Snowflake Cortex Analyst vs. 自建语义层 Schema Linking + AST 约束解码容量与 TCO 精算

> **导读 / 适用读者**：本文面向规划**高管经营驾驶舱自然语言问数（ChatBI）、财务/供应链自助取数 Agent 与跨多云数据仓库（Fabric / Snowflake / Databricks / StarRocks）智能分析平台**的 **Cloud & AI Solution Architect**。全文严格从**全库原始物理表 DDL 暴力塞入反模式（`150+ Tables = 32K Tokens`）vs. 公有云原生问数服务（`Microsoft Fabric Data Agent` / `Snowflake Cortex Analyst` / `Databricks AI/BI Genie`）vs. 自建三阶问数流水线（`语义模型层 MDL + 4×L40S 外键子图 Schema Linker (Top-8 表 = 2,400 Tokens) + 16×H200 XGrammar SQL AST 列名约束解码 + EXPLAIN 预检门禁`）**出发，彻底讲透：**为什么把 `150` 张物理表的 `CREATE TABLE`（`32K` Tokens）直接塞进大模型会让 SQL 执行准确率（EX）跌至 `64.2%`、产生 `22.5%` 的假列名幻觉重试并烧掉 `64× H200`（`$4.61M`）？如何通过“`4× L40S` 外键子图选表剪枝（Prompt 压缩 `-92.7%` 至 `2,400` Tokens）+ 统一业务指标语义层（MDL）+ `16× H200` 目录列名 Trie 约束解码”，将假列名/语法错误压至 `0.0%`、准确率拉升至 `93.8%`（`+29.6 pts`），并将 3 年 GPU TCO 从 `$4.61M` 压降至 `$1.25M`（立省 `$3.36M / -72.9%`）？**
> - **英文伴侣版本 (English Companion)**：[Enterprise Text-to-SQL & BI Data Agent Selection: Fabric Data Agent / Cortex Analyst vs. Semantic MDL + 4×L40S Schema Linker + 16×H200 AST Sizer](./enterprise-text-to-sql-bi-agent-fabric-cortex-vs-schema-linking-ast-sizer-faq.en.md)
> - **交互式 H5 学习页 (`#479`)**：[text-to-sql-bi-agent-fabric-cortex-vs-schema-ast-lab.html](../h5/text-to-sql-bi-agent-fabric-cortex-vs-schema-ast-lab.html)
> - **独立 HTML 计算器**：[enterprise-text-to-sql-bi-agent-fabric-cortex-vs-schema-linking-ast-sizer.html](../reports/enterprise-text-to-sql-bi-agent-fabric-cortex-vs-schema-linking-ast-sizer.html)
> - **7-Card 4:5 视觉报告**：[enterprise-text-to-sql-bi-agent-fabric-cortex-vs-schema-linking-ast-sizer-cards.html](../reports/enterprise-text-to-sql-bi-agent-fabric-cortex-vs-schema-linking-ast-sizer-cards.html)

![Enterprise Text-to-SQL BI Data Agent Sizer Summary](../../assets/svg/enterprise-text-to-sql-bi-agent-fabric-cortex-vs-schema-linking-ast-sizer-faq-summary.svg)

---

## 一、Executive Summary：3 分钟看懂核心结论

| 核心决策指标（`1,500` 张企业数仓表 · `300 QPS` BI 问数并发） | ⛔ 反模式：每次塞入 `150` 张原始物理表 DDL（`32K` Tokens）+ 无约束生成 | ☁️ 方案 A：`Microsoft Fabric Data Agent / Snowflake Cortex Analyst` | ✅ 方案 B（推荐跨引擎/高并发）：`MDL 语义层 + 4×L40S 选表 + 16×H200 AST 约束解码` | 架构收益 / 选型依据 |
| :--- | :--- | :--- | :--- | :--- |
| **单次问数输入 Schema Tokens** | `32,768 Tokens`（`150` 张原始物理表全字段 DDL） | 托管语义视图（建议 `≤20` 张宽表） | **`2,400 Tokens`（外键子图剪枝至 `Top-8` 语义视图 + 每列 3 个枚举示例值）** | **Prompt 算力削减 `-92.7%`** |
| **SQL 语法错误与虚构列名率** | `22.5%`（生造不存在的列名，触发 2–3 轮报错重试） | `<1.5%` | **`0.0%`（`XGrammar` SQL 方言文法 + 数据目录真实列名 Trie 掩码）** | **彻底根除假列名与语法报错** |
| **业务口径一致的执行准确率（EX）** | `64.2%`（同名异义字段搞混、漏写有效订单过滤条件） | `91.5%`（基于 Power BI DAX / YAML 语义模型） | **`93.8%`（标准指标定义层 MDL 固化 `GMV/毛利/留存` 公式）** | **准确率跃升 `+29.6 pts`** |
| **所需 GPU 规模与 3 年 TCO** | `64× H200`（**`$4.61M`**） | 按 Fabric CU / Snowflake Credits 计费 | **`16× H200 + 4× L40S = 20 GPUs`（`$1.25M`）** | **3 年立省 `$3.36M`（`-72.9%`）** |

---

## 二、为什么企业 Text-to-SQL 失败率高，90% 不是因为大模型不够大，而是“缺少语义层（MDL）与 Schema 剪枝”？

```mermaid
flowchart LR
    subgraph Bad["⛔ 反模式：150 张底层物理表 DDL (32K) 硬塞大模型 (64× H200 = $4.61M)"]
        B1["数仓字段名为 amt_v2_net / flg_del<br/>无业务指标定义与枚举值说明"] --> B2["塞入 150 张表导致 JOIN 路径混乱<br/>22.5% 概率捏造不存在的列名"]
        B2 --> B3["报错后多轮带 32K 上下文重试<br/>EX 准确率仅 64.2% · 烧掉 64× H200"]
    end
    subgraph Good["✅ 生产范式：MDL 语义层 + 4×L40S 子图选表 + 16×H200 AST 约束解码 ($1.25M)"]
        G1["Stage 1: 4× L40S 外键子图检索<br/>1,500 张表精准召回 Top-8 视图 (2.4K Tokens)<br/>注入 MDL 认证公式与列枚举值"] --> G2["Stage 2: 16× H200 + XGrammar AST<br/>仅允许输出合法 SQL 关键字与 Top-8 表真实列名<br/>0.0% 假列名幻觉"]
        G2 --> G3["Stage 3: 只读 EXPLAIN 分区键门禁<br/>拦截无日期分区全表扫描 · EX 达 93.8%"]
    end
```

### 灵魂拷问 1：`Microsoft Fabric Data Agent` vs. `Snowflake Cortex Analyst` vs. `Databricks AI/BI Genie` vs. 自建 `WrenAI / Vanna + vLLM`，如何选型？
- **四大平台选型决策边界**：
  1. **单一数仓生态原生闭环**：若企业数据 100% 沉淀在 `Microsoft OneLake / Power BI Semantic Models`，直接启用 **`Microsoft Fabric Data Agent`**（天然复用已治理好的 Power BI DAX 度量值与 Entra ID RLS 行级权限）；同理，全量在 Snowflake 上则选 **`Cortex Analyst`**（基于 Semantic Model YAML），全量在 Unity Catalog 上则选 **`Databricks Genie`**；
  2. **跨引擎联邦查询与高并发私有化部署（`≥100 QPS`）**：当企业同时拥有 `StarRocks / ClickHouse / Trino / Oracle / PostgreSQL` 多套异构数据源，必须构建独立于单一云厂商的 **`统一语义建模层（MDL，如 WrenAI / Cube / MetricFlow） + 4× L40S Schema Linker + 16× H200 AST 受控 SQL 引擎`**，一次定义业务指标（如“净营收 = 含税销售额 - 退货额 - 内部调拨”），自动编译为各底层引擎方言！

---

## 三、生产落地 Checklist

- [ ] **禁止直接暴露底层 ODS/DWD 物理表**：大模型只能访问经过数据团队治理的 **DWS 宽表或 MDL 语义视图**，并为状态枚举列注入 Top-5 真实取值示例（Value Samples）；
- [ ] **Schema Linking 剪枝至 `≤10` 张表**：使用 `4× L40S` 运行向量 + 外键连通子图重排，将单次 Prompt 的 Schema 严格控制在 `2,000–3,000` Tokens 以内；
- [ ] **AST 语法约束与 `EXPLAIN` 成本防爆门禁**：启用 `XGrammar` 绑定真实列名 Trie，并在真正执行 SQL 前强制跑一次 `EXPLAIN` 校验是否命中日期分区键（Partition Key），严防大模型写出全表扫描拖垮数仓。
