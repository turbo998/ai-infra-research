# 企业级智能体长短期记忆与会话状态底座（`Mem0` vs. `Zep 时序知识图谱` vs. `LangGraph Postgres+Redis` vs. `Cosmos DB`）选型及容量精算指南（`#971`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-agent-memory-zep-mem0-rolling-summary-971-faq.en.md`)](enterprise-agent-memory-zep-mem0-rolling-summary-971-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#586`)**: **[打开 50 轮对话阶梯折叠计算器（避开滑窗毁缓存陷阱）、Mem0 vs Zep vs Cosmos 矩阵与时序记忆沙盘](../h5/agent-memory-zep-mem0-rolling-summary-971-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-agent-memory-zep-mem0-rolling-summary-971-sizer.html](../reports/enterprise-agent-memory-zep-mem0-rolling-summary-971-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-agent-memory-zep-mem0-rolling-summary-971-cards.html](../reports/enterprise-agent-memory-zep-mem0-rolling-summary-971-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [前缀缓存与四段式 Prompt (`#942`)](enterprise-prefix-caching-radix-cacheblend-template-942-faq.md) · [多模态长上下文 EPD 集群 (`#949`)](enterprise-long-context-multimodal-cluster-selection-949-faq.md)

![Enterprise Agent Memory & Rolling Summary Sizer Summary](../../assets/svg/enterprise-agent-memory-zep-mem0-rolling-summary-971-faq-summary.svg)

---

## 📌 一、一页纸核心结论速览（Executive Summary）

当企业智能体进入 **50 轮以上的长周期伴随服务（财富管理顾问、慢病健康管理、跨周研发协同 Agent）** 时，架构师在处理“历史对话与长期记忆”时最容易掉进两个毁灭性的反模式：
1. **反模式 A：“原样全量拼接历史对话（Full-History Append）”——第 50 轮单次请求膨胀到 `42,000` Token，显存与成本 quadratic 级失控**！
2. **反模式 B（最隐蔽的算力杀手！）：“逐轮滑动窗口剔除（`Sliding-Window Pop(0)`，每新增第 $N$ 轮就删掉最早的第 1 轮）”**：
   - 很多工程师以为保留最近 10 轮、每轮删掉最老 1 轮能省 Token；殊不知**只要你删掉了对话历史开头的第 1 轮，后面第 2~10 轮的所有 Token 绝对位置（Positional Offset）和前缀哈希全部改变，导致 `vLLM / SGLang` 的 `Radix Prefix Cache` 命中率从 `90%` 瞬间暴跌为 `0%`（每轮都要把全部 10 轮历史从头重算一遍 Prefill，白烧 `48× H200 = $3.46M`）！**

**三大黄金选型与定容铁律（将历史记忆 Token 砍掉 `-91.4%`，同时保住 `89.5%` 前缀缓存命中率，集群从 `48× H200` 压至 `16× H200`，3 年净省 `$2.31M / -66.7%`）**：
1. **严禁逐轮滑窗剔除，必须采用“$K=10$ 轮阶梯式异步折叠（`Epoch-Aligned Rolling Compaction`）”**：
   - 在第 `1~10` 轮期间，对话严格只追加不修改前文（**第 2~10 轮 100% 命中前缀缓存**）；
   - 到达第 `10` 轮边界时，后台异步将前 8 轮（连同庞大的历史工具返回 JSON）压缩为一段 **`400` Token 的不可变里程碑摘要块（Epoch Summary Block）**，第 `11~20` 轮再基于该新起点继续追加——全周期平均历史上下文从 `42,000` Token 压至 **`3,600` Token（`-91.4%`）**，且 `90%` 的轮次完全命中前缀缓存！
2. **跨会话长期记忆必须引入“双时态知识图谱（`Bi-Temporal Knowledge Graph`，如 `Zep / Graphiti` 或 `Mem0`）”**：
   - 纯向量检索会把用户 3 个月前说的“我住在北京”和昨天刚说的“我搬到上海了”同时召回造成冲突幻觉；通过记录每条事实的 `(valid_from, invalid_at)` 时间戳，在新事实写入时自动将旧事实标为失效（Invalidated），长期偏好召回准确率从 `64.0%` 跃升至 **`94.8%`**！

| 评估指标（50 轮长周期多步工具智能体 · `200 QPS`） | ⛔ 原样全量拼接 50 轮历史 (`42,000` tok) | ⚠️ 逐轮滑窗 `Pop(0)` 保留近 10 轮（**破坏前缀哈希，0% 缓存命中！**） | ✅ `$K=10$ 轮阶梯折叠` + 历史工具输出脱水 + `Zep/Mem0` 时序事实注入 (`16×H200`) | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **每轮实际重算的未缓存历史 Token** | `1,200 tok`（但占用高达 `42,000 tok` 的 KV 显存！） | **`8,500 tok/轮`（每次删首轮导致全窗口被迫重算 Prefill！）** | **`650 tok/轮`（上下文总量锁在 `3,600 tok`，且 90% 轮次命中前缀缓存）** | **显存砍 `-91.4%`，重算量砍 `-92.4%`** |
| **用户状态变更（搬家/改预算）跨周召回准确率** | `78.5%`（迷失在中间 Lost-in-the-Middle） | `52.0%`（超过 10 轮前的关键约束被直接丢弃） | **`94.8%`（双时态事实图谱自动淘汰过期记忆）** | **准确率提升 `+42.8 pts`** |
| **端到端首字延迟 (`P95 TTFT`)** | `1,420 ms` | `980 ms` | **`210 ms`（快 `6.76×`）** | **50 轮对话依然像第 1 轮一样快** |
| **所需 GPU 总规模与 3 年总 TCO** | `48× H200`（**`$3.46M`**） | `40× H200`（`$2.88M`） | **`16× H200`（`$1.15M`）** | **3 年净省 `$2.31M (-66.7%)`** |

---

## ⚖️ 二、四大企业级智能体记忆与状态存储底座横向选型矩阵（4-Stack Memory Matrix）

| 评估维度 | **`Zep / Graphiti` (开源双时态知识图谱)** | **`Mem0` (开源混合向量+图记忆层)** | **`LangGraph Checkpointer (Postgres + Redis)`** | **`Azure Cosmos DB (NoSQL + DiskANN 向量一体)`** |
| :--- | :--- | :--- | :--- | :--- |
| **核心记忆模型** | **双时态事态图谱 (`Episode ➔ Entity ➔ Bi-Temporal Edge`)** | **混合用户/会话/Agent 三级记忆提取 + 去重更新** | **工作流图节点状态快照（Thread Checkpoint）** + 键值存储 | **全球多活文档状态 + 原生内置 `DiskANN` 向量检索** |
| **事实冲突消解能力** | **⭐⭐⭐⭐⭐ 业界最强（原生 `valid_from / invalid_at` 时序演进）** | **⭐⭐⭐⭐⭐（LLM 自动判定 `ADD / UPDATE / DELETE` 记忆条目）** | ⭐⭐（仅存原始 State，需自行写摘要逻辑） | ⭐⭐⭐（底层高可用存储，需上层配记忆提取器） |
| **检索延迟 (`P95`)** | **`< 15 ms`**（内存图遍历 + BM25 + 向量混合） | `< 25 ms` | `< 5 ms`（按 `thread_id` 精确读取） | **`< 10 ms`（99.999% SLA 全球分布）** |
| **架构师首选适用场景** | **金融投顾、医疗慢病、客户关系等需追踪事实随时间演进的长期伴随 Agent** | **快速为多智能体系统加上个性化用户画像与跨会话偏好记忆** | **智能体短期会话内断点续跑（Time-Travel Debugging）与人工审批必选** | **全球跨区部署、要求极致免运维与单一数据库同时承载状态+向量的企业** |

---

## 🏗️ 三、`$K=10$ 轮阶梯式异步折叠` + 历史工具 JSON 脱水 + 双时态记忆参考架构（Reference Architecture）

```mermaid
flowchart TB
    Turn["当前第 t 轮对话"] --> Check{"t mod 10 == 0 ?<br/>(是否到达 10 轮折叠边界)"}

    Check -->|"否 (90% 轮次): 严格只追加不改前文"| Append["1A. 保持前缀 100% 稳定<br/>[块0: 系统指令 + Top-5 长期有效事实]<br/>+ [块1: 上一阶梯里程碑摘要 (400 tok)]<br/>+ [块2: 本阶梯内近 1~9 轮对话 (100% 命中 Radix 缓存!)]"]

    Check -->|"是 (每满 10 轮): 异步触发阶梯折叠"| Compact["1B. 后台异步记忆提炼器 (不阻塞当前回答!)<br/>① 将前 8 轮对话压成 400 tok 新里程碑摘要<br/>② 将旧轮次中超过 2,000 tok 的原始工具 JSON 替换为 50 tok 结论指针<br/>③ 抽取新增实体事实写入 Zep / Mem0 双时态图谱 (标记旧冲突事实 invalid_at)"]

    Append & Compact --> Engine["2. SGLang / vLLM 推理池 (16× H200 · P95 TTFT = 210 ms)"]
```

---

## ✅ 四、上线前核对清单（Pre-Production Checklist）

- [ ] **立即排查代码库中的 `messages.pop(0)` 或 `messages[-10:]` 逐轮切片逻辑**——改为 **每满 $K=8\sim 10$ 轮才做一次批量截断/摘要重锚定（Epoch Compaction）**，立刻恢复 `85%+` 的前缀缓存命中率；
- [ ] **对“超过 2 轮之前的历史工具返回大 JSON（`ToolMessage`）”执行原地摘要脱水**：第 1 轮调用 SQL 返回的 `5,000` Token 明细表只保留在外部存储中，进入第 3 轮后在上下文中仅保留 `100` Token 的结构化结论摘要与引用 ID。
