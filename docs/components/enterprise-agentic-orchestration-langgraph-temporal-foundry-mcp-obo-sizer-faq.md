# 企业级有状态多智能体编排（`LangGraph` vs. `Temporal + MCP` vs. `Foundry Agent`）、工具 Schema 动态剪枝与 `OBO` 零信任权限算卡指南（#809）

> **Language / 语言**: **简体中文** | [English](./enterprise-agentic-orchestration-langgraph-temporal-foundry-mcp-obo-sizer-faq.en.md) · [📱 打开交互式 H5 精读与多智能体/MCP 算卡沙盘](../h5/agentic-orchestration-langgraph-temporal-foundry-mcp-obo-lab.html) · [🧮 打开独立交互计算器 (Sizer)](../reports/enterprise-agentic-orchestration-langgraph-temporal-foundry-mcp-obo-sizer.html) · [🃏 查看 7-Card 4:5 评测报告](../reports/enterprise-agentic-orchestration-langgraph-temporal-foundry-mcp-obo-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_agentic_orchestration_langgraph_temporal_foundry_mcp_obo_sizer/README.md) · [返回总目录](../full-catalog-zh.md)

![企业级有状态多智能体编排 LangGraph vs Temporal vs Foundry 与 MCP Schema 剪枝及 OBO 权限算卡总览](../../assets/svg/enterprise-agentic-orchestration-langgraph-temporal-foundry-mcp-obo-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速览）

| 评估维度 | 方案 A：无持久化纯内存 Python 协程编排 + 全量 `250` 个 MCP 工具全塞进 Prompt + 共享超级密钥 | 方案 B：`LangGraph + Postgres Checkpointer` + 全量 `250` 个 MCP 工具定义直塞 | 方案 C：`Temporal` 事件溯源持久化 + 全量工具塞入（未做动态工具检索剪枝） | 方案 D：**`Temporal / Durable LangGraph` 事件脱水和幂等恢复 + `MIG` 向量动态剪枝 Top-8 MCP 工具 (`-93.4%` 工具税) + `Entra OBO` 权限交集** ✅ |
|---|---|---|---|---|
| **目标企业 Agent 规模（可调基准）** | **`50,000` 个并发在途长周期业务流**（每个任务平均 `12` 步工具调用，含分钟/小时级人工审批挂起，总推理步吞吐 `600 Steps/s`，连接集团 **`250` 个 MCP 工具**） | 同左（虽然每步写一次数据库快照，但每次调用仍把全部 `250` 个 MCP 工具 JSON Schema 塞进 Prompt） | 同左（解决了长周期挂起零内存驻留，但仍受困于每步 `6,400` 词的工具 Schema Prompt 膨胀） | 同左（挂起工作流 `100%` 内存脱水落盘 + 每步先由 `MIG` 上的 `BGE-M3` 在 `3.2ms` 内检索出最相关的 `Top-8` 工具 + 每步签发最小权限 `OBO Token`） |
| **每步携带的 MCP 工具定义 Token 税** | **`6,400 Tokens / 步` ❌**（`250` 个工具 Schema 占每步输入 Prompt 的 **`76.2%`！**且工具过多导致选错工具率飙至 `14.8%`） | **`6,400 Tokens / 步` ❌** | **`6,400 Tokens / 步` ❌** | **仅 `420 Tokens / 步` ✅（动态只注入 Top-8 相关 MCP 工具，工具定义 Token 税暴砍 `-93.4%`，工具选择准确率从 `85.2%` 跃升至 `98.6%`！）** |
| **容器重启 / 外部 API 超时导致的重跑浪费** | **`+22.4%` 全链路重跑浪费 ❌**（任一 Pod 驱逐或第 11 步超时即迫使前 10 步 LLM 推理全部作废重算！） | `+3.5%` | **`0.0%` ✅（确定性事件日志重放，从第 11 步断点精准续跑）** | **`0.0%` 重算浪费 ✅ + 等待人工审批期间占用 `0 MB` Worker 内存（宿主机从 `80` 台压至 `12` 台，省 `-85.0%`）** |
| **跨租户越权风险 (`OWASP ASI03`)** | **极高危 ❌**（共用单一后台 Service Principal API Key，Prompt 注入即可读取全公司高管薪资表） | 高危（静态凭证未与当前登录员工 ACL 绑定） | 中危 | **`0.0%` 越权 ✅（强制执行 `Effective_Perm = User_Entra_ACL ∩ Agent_Manifest_Scope ∩ Step_Intent` 动态交集令牌）** |
| **承载 `600 Steps/s` 所需 GPU + CPU 规模** | **`112× H200` + `80` 台 CPU 节点** | **`96× H200` + `32` 台 CPU 节点** | **`88× H200` + `12` 台 CPU 节点** | **`40× H200` + `12` 台 CPU 节点 ✅（砍掉 `6,400` 工具税与 `22.4%` 重跑后，GPU 卡数锐减 `-64.3%` / 少买 72 张 H200！）** |
| **3 年全栈总拥有成本 (3-Yr TCO)** | **`$984.0万`**（`$882万` GPU + `$102万` CPU） | **`$796.8万`** | **`$708.3万`** | **`$330.3万` ✅（`$315.0万` GPU + `$15.3万` CPU · 3 年累计净省 `$653.7万 / -66.4%`！）** |

---

## 2. 灵魂拷问 Q&A：为什么把企业 250 个内部 API 接入 MCP 后，Agent 不仅变傻了（选错工具率 15%），而且把 GPU 账单撑爆了 2.8 倍？（Real-World Pain Points）

### Q1：什么是企业多智能体平台的“MCP 工具 Schema 膨胀税（Tool-Definition Token Tax）”与“无状态中断重跑黑洞”？
1. **黑洞 ①：250 个 MCP 工具定义吃掉每步 76% 的输入算力（`6,400 Tokens / Step`）**：
   - 当企业把 ERP、CRM、HR、ITSM、GitHub、Confluence 等 **`250` 个企业级 MCP 工具** 挂载给通用 Agent 时，每个工具的名称、描述与 JSON Schema 参数定义平均占 `25.6` 个 Token，合计高达 **`6,400 Tokens`**！
   - 一个 `12` 步的 Agent 任务，哪怕用户只问了一句 `100` 字的话，模型在 `12` 步循环中累计要吞下 $12 \times 6,400 = \mathbf{76,800\text{ 个工具定义 Token}}$！更致命的是，面对 250 个高度相似的 API（如 `get_customer_order_v1`、`query_order_history`、`fetch_b2b_order`），大模型的注意力被严重稀释，**工具误选率高达 `14.8%`**，引发大量报错重试！
   - **破局方案（`Hierarchical MCP Tool RAG / 动态工具 Schema 剪枝`）**：绝不将全部 250 个工具塞进上下文！在每步规划前，将当前子任务意图送入 `H200 硬件 MIG` 上的 `BGE-M3 + Reranker`（耗时仅 **`3.2 ms`**），从 250 个 MCP 工具库中精准召回 **`Top-8` 个候选工具（仅占 `420 Tokens`，削减 `-93.4%` 工具 Token 税！）**，工具选择准确率瞬间从 `85.2%` 飙升至 **`98.6%`**！

2. **黑洞 ②：长周期有状态工作流的“内存驻留与崩溃重跑”**：
   - 真实企业 Agent 经常需要调用耗时 30 秒的外部报表 API，或者挂起等待主管在 Teams/钉钉点击“批准采购”（耗时数小时）；
   - 如果用普通内存态 Python 协程（`asyncio.sleep` 或常驻 WebSocket）保持上下文，不仅 **`50,000` 个挂起会话会吃光 `320 GB` 主机内存（需 `80` 台服务器）**，而且一旦 K8s 发生滚动发版、Spot 节点回收或第 11 步网络超时，**前 10 步已消耗的数万个 LLM Token 全部作废从头重跑（浪费 `+22.4%` 总算力）**！
   - **破局方案（`Temporal / Durable LangGraph` 事件溯源状态脱水 + 幂等 Tool 缓存）**：每完成一步 LLM 推理或 MCP 工具调用，立即将 **`18 KB` 增量状态事件（Delta Event）** 写入持久化日志；凡进入外部 I/O 或人工审批等待的 Agent **立即从 Worker 内存中 `100%` 脱水卸载（占 `0 MB` RAM）**，待回调到达时在任意健康节点毫秒级恢复并从断点继续——将编排器宿主机从 `80` 台砍至 **`12` 台（`-85.0%`）**，重跑算力浪费归零！

### Q2：为什么绝对禁止给企业 Agent 配置“共用后台管理员 API Key”，必须强制实施 `OAuth2 OBO (On-Behalf-Of)` 三维权限交集？
- 如果 Agent 后端使用一个拥有全库读权限的静态 `Service Principal` 去查询 SharePoint 或 SQL 数据库，攻击者只需在普通文档里埋入一句间接提示词注入（Indirect Prompt Injection），就能操控 Agent 越权调取 CEO 的薪酬表或未公开财报（**OWASP Agentic Top 10 头号风险 `ASI03: Identity & Privilege Abuse`**）！
- **零信任铁律（三维权限交集令牌 `OBO Token Attenuation`）**：
  $$\text{Permission}_{\text{MCP\_Call}} = \text{ACL}(\text{Current\_User}) \cap \text{Scope}(\text{Agent\_Manifest}) \cap \text{Intent}(\text{Current\_Step})$$
  每当 Agent 准备调用某个 MCP Server 时，网关通过 **Microsoft Entra ID / OAuth 2.0 On-Behalf-Of (`OBO`) 协议**，用当前登录员工的身份令牌换取一张 **仅对该员工有权限访问的目录、且仅限当前步骤所选 Top-8 工具只读/受限写、有效期仅 `5 分钟` 的短命子令牌（Downscoped JWT）**——即使大模型被 100% 越狱，底层 MCP Server 也会因 JWT 签名权限不足直接在网关层硬拒绝（**跨租户越权率 `0.0%`**）！

---

## 3. 企业级有状态多智能体（`Temporal/LangGraph + MCP 动态剪枝 + Entra OBO`）参考架构图

```mermaid
flowchart TD
    subgraph User["1. 企业员工发起复杂多步任务 (50,000 并发长周期工作流 · 600 Steps/s)"]
        U1["员工携带个人 Entra ID / OIDC 登录态 JWT 发起请求"]
    end

    subgraph Durable["2. 事件溯源持久化编排层 (Temporal / Durable LangGraph · 12 台 CPU 节点)"]
        D1["Deterministic Workflow Engine (每步落盘 18KB Delta Event)<br/>等待外部 API / 人工审批时 100% 内存脱水 (0MB RAM 驻留 · 0% 崩溃重跑浪费)"]
        U1 --> D1
    end

    subgraph Prune["3. MCP 工具 Schema 动态检索剪枝器 (运行于 H200 硬件 MIG · 耗时 3.2ms)"]
        P1["企业全量注册 250 个 MCP 工具 (若全塞入 = 6,400 Tokens/步 ❌)"]
        P2["按当前 Step 意图向量检索 Top-8 候选工具 Schema<br/>每步工具定义从 6,400 词暴砍 -93.4% 至 420 词! 工具准确率 85.2% -> 98.6%"]
        D1 --> P2
        P1 -. "索引库" .-> P2
    end

    subgraph LLM["4. 核心推理池 (40x H200 · 比未剪枝方案少买 72 张 H200!)"]
        L1["LLM 仅阅读 420 词精简 Schema + XGrammar 生成 100% 合法 MCP 调用参数"]
        P2 --> L1
    end

    subgraph OBO["5. 零信任 OBO 权限交集网关与 MCP 执行平面"]
        O1["Entra OBO 动态降权交换：签发 5min 短命令牌<br/>Effective_Perm = User_ACL ∩ Agent_Scope ∩ Top8_Tools (0.0% 越权泄漏!)"]
        L1 --> O1 --> D1
    end

    style Durable fill:#eff6ff,stroke:#2563eb,stroke-width:2px
    style Prune fill:#fef3c7,stroke:#d97706,stroke-width:2px
    style OBO fill:#ecfdf5,stroke:#059669,stroke-width:2px
```

---

## 4. 四种企业多智能体与 MCP 工具编排架构定量对比矩阵（`50,000` 并发工作流 · `600 Steps/s`）

| 评估指标 | 方案 A：内存态 Python + 全量 `250` 工具 + 共享密钥 | 方案 B：`LangGraph Postgres` + 全量 `250` 工具 | 方案 C：`Temporal` 持久化 + 全量 `250` 工具 | 方案 D：**`Temporal/Durable LangGraph` + `Top-8` MCP 剪枝 + `Entra OBO`** ✅ |
|---|---|---|---|---|
| **每步 MCP 工具 Schema Token 数** | `6,400 Tokens` ❌ | `6,400 Tokens` ❌ | `6,400 Tokens` ❌ | **`420 Tokens` ✅（削减 `-93.4%` 工具定义税）** |
| **工具选择准确率 (`Tool Selection Acc`)** | `85.2%` ❌（250 工具混淆） | `85.2%` ❌ | `85.2%` ❌ | **`98.6%` ✅（提升 `+13.4 pts`）** |
| **故障/重启导致的 LLM 重跑浪费** | `+22.4%` ❌ | `+3.5%` | `0.0%` ✅ | **`0.0%` ✅（步级幂等事件日志断点续跑）** |
| **挂起等待期内存与编排服务器数** | `320 GB`（`80` 台 CPU 机） | `128 GB`（`32` 台 CPU 机） | `18 GB`（`12` 台 CPU 机） | **`18 GB`（`12` 台 CPU 机 · 省 `-85.0%` 宿主机）** |
| **跨租户越权攻击成功率 (`ASI03`)** | `100%` 可被注入越权 ❌ | 高危 ❌ | 中危 | **`0.0%` ✅（`User ∩ Agent` 硬件/密码学 OBO 隔离）** |
| **所需 GPU + CPU 规模与 3 年 TCO** | `112× H200` + `80` CPU（`$984.0万`） | `96× H200` + `32` CPU（`$796.8万`） | `88× H200` + `12` CPU（`$708.3万`） | **`40× H200` + `12` CPU（`$330.3万` · 3 年净省 `$653.7万 / -66.4%`）** |

---

## 5. 生产落地核对清单（Pre-Production Solution Architect Checklist）

- [ ] **1. 当企业注册的 MCP 工具总数超过 `20` 个时，强制开启“语义路由动态 Schema 剪枝（Top-K Tool Retrieval）”**：每步仅向大模型上下文注入最相关的 `5–10` 个工具 Schema，严禁一次性傾倒上百个工具定义。
- [ ] **2. 所有跨系统写操作与耗时 `>5 秒` 的 Agent 工作流必须运行在持久化状态引擎（`Temporal / Durable Task / LangGraph Checkpointer`）之上**：为每个外部 MCP 工具调用绑定唯一幂等键（`Idempotency-Key = workflow_id + step_seq`），彻底杜绝崩溃重试导致的重复扣款或重复发信。
- [ ] **3. 全面废除 Agent 静态共享 API Key，强制接入 `OAuth 2.0 On-Behalf-Of (OBO)` 令牌降权**：确保 Agent 永远无法访问当前发起请求的员工本人在底层数据库中无权查看的任何一行记录。
