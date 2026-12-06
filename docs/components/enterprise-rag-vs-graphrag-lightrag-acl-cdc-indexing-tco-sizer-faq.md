# 企业级生产 RAG vs. `GraphRAG / LightRAG` 建索引成本、增量更新（`CDC`）与文档级权限隔离（`ACL Security Trimming`）选型算卡指南（#813）

> **Language / 语言**: **简体中文** | [English](./enterprise-rag-vs-graphrag-lightrag-acl-cdc-indexing-tco-sizer-faq.en.md) · [📱 打开交互式 H5 精读与 GraphRAG/ACL 算卡沙盘](../h5/rag-vs-graphrag-lightrag-acl-cdc-indexing-tco-lab.html) · [🧮 打开独立交互计算器 (Sizer)](../reports/enterprise-rag-vs-graphrag-lightrag-acl-cdc-indexing-tco-sizer.html) · [🃏 查看 7-Card 4:5 评测报告](../reports/enterprise-rag-vs-graphrag-lightrag-acl-cdc-indexing-tco-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_rag_vs_graphrag_lightrag_acl_cdc_indexing_tco_sizer/README.md) · [返回总目录](../full-catalog-zh.md)

![企业级生产 RAG vs GraphRAG/LightRAG 建索引成本、增量更新与文档级 ACL 权限隔离算卡总览](../../assets/svg/enterprise-rag-vs-graphrag-lightrag-acl-cdc-indexing-tco-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速览）

| 评估维度 | 方案 A：全量语料无脑跑社区聚类 `Naive GraphRAG` (`Leiden Community Summary` · 全库 `2.5亿` 切片抽图) | 方案 B：纯扁平混合检索 `Flat Hybrid RAG` (`Dense + BM25 + Reranker` · 无图关系层) | 方案 C：全量 `LightRAG`（双层实体/关系向量图，免社区重聚类，但全库抽图仍贵） | 方案 D：**`88/12` 意图分级路由 (`88%` `Roaring-Bitmap ACL` 扁平混合 RAG + `12%` 核心域受控 `LightRAG` + 源切片级 ACL 过滤)** ✅ |
|---|---|---|---|---|
| **目标企业知识库规模（可调基准）** | **`5,000万篇` 内部文档（`2.5亿` 个切片，`15%/月` 增量修改 `CDC`，`10万` 员工细粒度 SharePoint/AD 文档权限，`400 QPS` 检索）** | 同左（其中 `88%` 查询为单/多文档具体事实定位，`12%` 为跨百篇文档的股权穿透/供应链影响链/全局趋势归纳） | 同左（利用实体与关系边的向量索引替代全局 Leiden 社区重算） | 同左（仅对真正需要多跳关系推理的 **`12%` 核心制度/研发/供应链高价值子库** 构建 `LightRAG` 增量图谱，且每条边强制绑定源文档 `ACL Bitset`） |
| **建索引与月度增量更新 (`CDC`) Token 消耗** | **`625.0B Tokens` 首建 + `93.8B Tokens/月` 重建 ❌**（任何文档增删都会改变 Leiden 社区边界，迫使周期性重算全局社区摘要！） | **`0` LLM 抽图 Tokens**（仅跑 Embedding 模型，成本极低） | `310.0B` 首建 + `46.5B/月` 增量（免全局重聚类，但全库抽图仍昂贵） | **仅 `36.2B` 首建 + `5.4B Tokens/月` 增量 ✅（抽图 Token 账单暴砍 `-94.2%`，增量文档 `3 秒` 实时入图免重建！）** |
| **细粒度文档级权限隔离 (`ACL Trimming`)** | **致命越权漏洞 ❌**（预生成的全局社区摘要把高管绝密并购文档与全员公开文档揉成了一段话，普通员工提问即触发机密泄漏！） | **`100.0%` 零泄漏 ✅**（检索前按员工 `Roaring Bitmap` 权限位图过滤） | 若不绑定源切片 ACL 同样越权 | **`100.0%` 零泄漏 ✅（在图遍历组装子图前，强制按 `Edge_Source_Doc_ID ∈ User_ACL_Bitmap` 剪除无权边，耗时仅 `2.1ms`！）** |
| **跨文档多跳/全局归纳准确率 (`Global F1`)** | `92.4%`（但无法在多权限生产环境安全开启） | **`52.0%` ❌**（Top-K 向量切片无法串起 5 跳股权/故障传播链） | `90.8%` | **`91.6%` ✅（比纯扁平 RAG 暴涨 `+39.6 pts`，同时保持单点事实问答 `94.5%` 高精度！）** |
| **建索引 + 在线服务所需总卡数 (`H200`)** | **`72× H200`**（`64` 卡常年跑抽图与社区重建 + `8` 卡服务 = **`$567.0万`** ❌） | `8× H200`（`$63.0万` · 多跳归纳不合格） | **`36× H200`**（**`$283.5万`**） | **仅需 `14× H200` ✅（`8` 卡在线服务 + `6` 卡增量 `LightRAG` 抽图 = `$110.3万`，比全量 GraphRAG 净省 `$456.8万 / -80.6%`！）** |

---

## 2. 灵魂拷问 Q&A：为什么 POC 时惊艳全场的 `GraphRAG`，一上万名员工的真实企业生产环境就因为“天价重建账单”和“权限串味越权”被迫下线？（Real-World Pain Points）

### Q1：为什么不能对企业全量 `2.5 亿` 个文档切片无脑运行标准 `Community-Summary GraphRAG`？
许多团队在跑完几百篇文档的 `GraphRAG` Demo 后直接推向全公司知识库，立刻撞上两堵无法逾越的工程高墙：
1. **第一堵墙：每个切片消耗 `2,500` 个 LLM 抽图 Token，且增量修改（`CDC`）触发全局 Leiden 社区雪崩重算**：
   - 标准 `GraphRAG` 需要调用大模型对每个文本块提取实体（Entities）、关系（Relationships）与声明（Claims），平均每个切片消耗约 `2,500` 个输入+输出 Tokens；对 `2.5 亿` 个切片全量抽图就要消耗 **`6,250 亿（625B）Tokens`**！
   - 更致命的是，企业每天有成千上万篇文档新增、修改或被撤销权限（每月 `15%` 变更率）。由于经典 `GraphRAG` 依赖 **层次化 Leiden 社区检测算法** 并预先生成每个社区的静态摘要（Community Summary），**一旦底层增删节点，社区划分边界就会改变，迫使定期重跑全局聚类与摘要生成**，光后台维护索引就要常年霸占 **`64× H200`（`$504.0万`）**！
2. **第二堵墙：预计算社区摘要彻底击穿企业文档级权限隔离（`ACL Security Trimming Breakdown`）**：
   - 在企业 SharePoint / Confluence / 飞书知识库中，文档 A（全员可见的产品周报）和文档 B（仅限董事会可见的并购估值表）都提到了“某核心供应商 X”；
   - 如果在索引期就把文档 A 和文档 B 的实体合并进同一个图社区，并由 LLM 预先生成一段包含“公司拟以 5 亿美元收购供应商 X”的 **静态社区摘要（Community Report）**，那么当任何一名普通员工提问“我们和供应商 X 有什么合作？”时，检索器一旦召回该社区摘要，就会直接酿成 **P0 级商业机密越权泄漏事故**！

### Q2：如何通过“`88/12` 意图分级 + `LightRAG` 增量双层图 + 边级 `Roaring-Bitmap ACL` 实时剪枝”同时解决成本、实时性与零越权？
1. **法则 ①：只对真正需要图关系的 `12%` 核心域语料开启 `LightRAG`（砍掉 `-94.2%` 抽图 Token）**：
   - 企业 `88%` 的日常日志、普通邮件与单点 FAQ 完全不需要图谱，用 **`#796` 的 `NVMe DiskANN + BM25 + MIG Reranker` 扁平混合 RAG** 即可达到 `94.5%` 准确率；
   - 仅将 **`12%` 强关联领域语料（如架构依赖图、供应链上下游、法务股权穿透、故障根因树）** 送入 **`LightRAG`（用 `7B FP8` 专精抽取模型提取实体与关系边并直接向量化，彻底抛弃昂贵且易失效的静态 Leiden 社区摘要）**！当新文档到达时，直接以增量方式插入节点与边向量，**`3 秒` 实时生效，无需全图重聚类**！
2. **法则 ②：在图遍历阶段强制执行“源切片 `Roaring-Bitmap ACL` 位与运算（Bitwise AND Pre-Filtering）”**：
   - **绝对禁止生成跨不同权限域文档的静态合并摘要**！
   - 图谱中的每一条关系边 $e = (u, v, r)$ 必须保留其出处切片集合 `source_chunk_ids`；当员工发起多跳查询时，引擎先取出该员工在 Redis/内存中的 **`Roaring Bitmap` 授权文档位图**，在 **`2.1 ms`** 内对候选子图的所有边执行硬件加速位与运算（`Edge_Doc_Bitmap & User_ACL_Bitmap != 0`），**将无权访问的边在送入大模型上下文前 `100%` 物理剔除**，实现 **`0.0%` 越权泄漏**！

---

## 3. 企业级零越权增量 `Hybrid RAG + Scoped LightRAG` 双路架构图（Reference Architecture）

```mermaid
flowchart TD
    subgraph Ingest["1. 增量 CDC 入库与 88/12 语料分级管线 (5,000万文档 · 15%/月更新)"]
        I1["全量 100% 文档 (2.5亿切片):<br/>提取 Dense + BM25 向量 + 绑定 SharePoint/AD 文档级 Roaring-Bitmap ACL"]
        I2["精选 12% 强关系核心域文档 (供应链/架构/股权/根因库):<br/>7B FP8 专精模型增量抽取 (Entity, Relation, Source_Chunk_ID) -> 3秒实时入 LightRAG 图谱<br/>(零全局 Leiden 社区重建 · 抽图 Token 暴砍 -94.2%!)"]
    end

    subgraph Query["2. 在线 400 QPS 查询意图路由与 2.1ms 硬件位图 ACL 强隔离"]
        Q0["员工携带 Entra ID 登录态提问 -> 展开员工授权文档位图 User_ACL_Bitmap"]
        Q1{"轻量查询意图分类器"}
        Q0 --> Q1
        Q1 -- "88% 具体事实/单点政策查询" --> R1["路径 A: 扁平混合检索 (#796 NVMe DiskANN + BM25)<br/>前置 Roaring-Bitmap ACL 过滤 -> MIG Cross-Encoder 重排 Top-10"]
        Q1 -- "12% 跨文档多跳推理/全局关系归纳" --> R2["路径 B: LightRAG 双层实体+关系边向量检索<br/>强制执行 Edge_Source_Doc ∈ User_ACL_Bitmap 动态子图裁剪 (0.0% 跨权限串味!)"]
    end

    subgraph Synth["3. 零泄漏上下文组装与答案生成 (总集群仅 14x H200 = $110.3万)"]
        S1["合并授权文本块与授权关系子图 -> 主模型生成带精确切片引用溯源的回答<br/>单点事实准确率 94.5% · 多跳全局 F1 52.0% -> 91.6% (+39.6 pts) · 3年省 $456.8万"]
        R1 & R2 --> S1
    end

    Ingest -. "3秒实时 CDC 同步" .-> Query

    style Ingest fill:#eff6ff,stroke:#2563eb,stroke-width:2px
    style Query fill:#fef3c7,stroke:#d97706,stroke-width:2px
    style Synth fill:#ecfdf5,stroke:#059669,stroke-width:2px
```

---

## 4. 四种企业 RAG 与知识图谱架构定量选型对比矩阵（`2.5 亿` 切片 · `400 QPS`）

| 评估指标 | 方案 A：全库社区聚类 `Naive GraphRAG` | 方案 B：纯扁平混合检索 `Flat Hybrid RAG` | 方案 C：全库无差别 `LightRAG` | 方案 D：**`88/12` 混合路由 (`Flat Hybrid + 12% Scoped LightRAG + Bitset ACL`)** ✅ |
|---|---|---|---|---|
| **首建抽图 + 月度 CDC 增量 Tokens** | `625B` + `93.8B/月` ❌ | `0`（仅 Embedding） | `310B` + `46.5B/月` | **`36.2B` + `5.4B/月` ✅（砍掉 `-94.2%` 抽图算力）** |
| **增量文档修改生效延迟 (`CDC Lag`)** | `24–72 小时`（等社区重聚类） | **`< 2 秒`** | **`< 3 秒`** | **`< 3 秒` ✅（实时增删边与 ACL 位图）** |
| **细粒度文档权限隔离 (`ACL Leak %`)** | **严重越权泄漏 ❌（社区摘要混入密件）** | `0.0%` 泄漏 ✅ | 需改造边级过滤 | **`0.0%` 泄漏 ✅（边级 `Roaring-Bitmap` 实时裁剪）** |
| **单点事实问答 / 跨文档多跳 `Answer F1`** | `91.0%` / `92.4%` | `94.5%` / **`52.0%` ❌** | `93.8%` / `90.8%` | **`94.5%` ✅ / `91.6%` ✅（兼得双项最高分！）** |
| **建索引 + 服务总卡数与 3 年 TCO** | `72× H200`（`$567.0万` ❌） | `8× H200`（`$63.0万`） | `36× H200`（`$283.5万`） | **`14× H200`（`$110.3万` · 比全量 GraphRAG 净省 `$456.8万 / -80.6%`）** |

---

## 5. 生产落地核对清单（Pre-Production Solution Architect Checklist）

- [ ] **1. 严禁在多权限级别混杂的企业知识库上预生成跨文档静态合并摘要（Global Community Summary）**：任何图节点与关系边必须保留原始 `doc_id` 列表，并在检索期动态按当前提问者的 `Roaring-Bitmap ACL` 裁剪子图。
- [ ] **2. 采用 `LightRAG` 双层实体/关系向量图替代全图 Leiden 社区重聚类**：确保每天新增、修改或权限变更的文档能在 `3 秒` 内通过增量边增删实时生效。
- [ ] **3. 用 `7B FP8` 微调实体抽取模型替代 `70B/GPT-4o` 做后台构图，并将构图范围收敛在 `10%–15%` 强关联业务域**：将构图成本再压降 `90%+`。
