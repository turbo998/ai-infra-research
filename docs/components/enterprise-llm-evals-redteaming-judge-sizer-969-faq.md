# 企业级大模型持续评测、CI/CD 回归门禁与自动红队（`Promptfoo / PyRIT / Garak` vs. `Ragas / DeepEval` 及 `14B 校准裁判模型`）选型精算指南（`#969`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-llm-evals-redteaming-judge-sizer-969-faq.en.md`)](enterprise-llm-evals-redteaming-judge-sizer-969-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#584`)**: **[打开周均 50 万次评测两级漏斗计算器、Promptfoo vs Ragas vs PyRIT 选型矩阵与 14B 裁判校准沙盘](../h5/llm-evals-redteaming-judge-sizer-969-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-llm-evals-redteaming-judge-sizer-969-sizer.html](../reports/enterprise-llm-evals-redteaming-judge-sizer-969-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-llm-evals-redteaming-judge-sizer-969-cards.html](../reports/enterprise-llm-evals-redteaming-judge-sizer-969-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [实时安全护栏与 GPU TEE (`#961`)](enterprise-ai-guardrails-confidential-gpu-tee-961-faq.md) · [GenAI 可观测与 Langfuse v3 (`#954`)](enterprise-genai-observability-otel-langfuse-finops-954-faq.md)

![Enterprise LLM Evals & Automated Red-Teaming Summary](../../assets/svg/enterprise-llm-evals-redteaming-judge-sizer-969-faq-summary.svg)

---

## 📌 一、一页纸核心结论速览（Executive Summary）

当企业 AI 平台进入规模化迭代（每次改一行 Prompt、换一个量化版本或升级 RAG 切块策略都要跑回归测试，每周累计执行 **`50 万条测试样本 × 5 项指标 = 250 万次评测断言`**）时，直接拿昂贵的商业旗舰 API（如 GPT-4o）或 `24× H200` 上的 `235B/671B` 大模型充当 `LLM-as-a-Judge（大模型裁判）` 会引发两大工程灾难：
1. **评测比生产还贵（3 年烧掉 `$1.85M`），且单次 PR 回归门禁排队 `4.5 小时` 拖慢研发交付**！
2. **“让大模型打 1~10 分”的粗放裁判 Prompt 存在严重的“位置偏见（Position Bias，偏爱第一个选项）”与“长度偏见（偏爱长篇大论）”，同一条回答重跑三次分数波动高达 `28%`**！

**三大黄金选型与定容铁律（将评测与人类专家一致性 `Spearman r` 提至 `0.94`，PR 门禁从 `4.5h` 压至 `14 分钟`，3 年净省 `$1.70M / -91.9%`）**：
1. **两级评测漏斗（`65% 确定性代码/AST 断言 + 35% 语义裁判模型`）**：
   - **第一级（占 `65%` 断言，`0` GPU 成本，毫秒级）**：JSON Schema 合法性、工具参数名匹配、SQL 语法树可解析性、引用编号 `[1]` 是否真实存在、违禁词正则等，100% 用 **`Promptfoo` 确定性代码断言（Python/JS/AST）** 解决，若第一级不过直接判负，绝不浪费 GPU 去跑语义裁判！
   - **第二级（占 `35%` 断言，跑在 `4× L40S` 上的 `Qwen3-14B / Prometheus-2 FP8` 专用量表裁判模型）**：仅对“事实忠实度（Faithfulness）、回答相关性、语气合规”使用校准后的 **`14B` 专用裁判模型**，并把共享的评分量表（Rubric）锁死在静态前缀（命中 `88%` Radix 缓存），3 年硬件总成本仅 **`$0.15M`（净省 `-$1.70M / -91.9%`）**！
2. **废除 `1~10` 主观打分：强制采用“布尔原子拆解量表（`Binary 0/1 Atomic Rubrics`）+ 正反双序消偏（`Swap-Order De-Biasing`）”**：
   - 不问裁判“这段回答得几分”，而是拆成 3 个确定的 `Yes/No (0/1)` 问题（① 是否包含上下文以外的数字？② 是否回答了全部子问题？③ 是否包含免责声明？），将温度设为 `temperature = 0` 并读取 `Yes/No` 首词对数概率，与人类专家评分的 Spearman 相关性高达 **`0.94`**！

| 评估指标（每周 `50 万条` 样本 · `250 万次` CI/CD 质量与红队断言） | ⛔ 100% 调商业旗舰 API / `24×H200` 235B 裁判 (`1~10` 自由打分) | ⚠️ 未校准通用 `8B` 模型全量跑 `Ragas` | ✅ 两级漏斗（`65% Promptfoo 代码断言` + `35% 4×L40S 14B 原子量表裁判`） | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **需要调用 GPU 裁判模型的断言比例** | **`100.0%`**（连 JSON 格式校验都调大模型！） | `100.0%` | **`35.0%`（65% 格式/引用/工具校验由 CPU 代码 `0.2ms` 搞定！）** | **砍掉 `65%` 无效裁判算力** |
| **与人类领域专家评分相关性 (`Spearman r`)** | `0.89`（受 `1~10` 分主观漂移影响） | `0.72`（不可信） | **`0.94`（`0/1` 原子布尔量表 + 垂域 Golden Set 微调校准）** | **评测结论具备生产阻断公信力** |
| **单次版本发布 CI/CD 门禁耗时** | **`4.5 小时`** | `52 分钟` | **`14 分钟`（快 `19.3×`，支持每次 Git PR 自动拦截退化！）** | **真正融入敏捷研发流水线** |
| **所需评测硬件规模与 3 年总 TCO** | `24× H200` 或云 API（**`$1.85M`**） | `8× L40S`（`$0.24M`） | **`4× L40S`（`$0.15M`，含静态量表 Prefix Cache 加速）** | **3 年净省 `$1.70M (-91.9%)`** |

---

## ⚖️ 二、五大企业级大模型评测与自动红队（Red-Teaming）工具横向选型矩阵（5-Tool Matrix）

| 评估维度 | **`Promptfoo` (开源 MIT · CLI/CI 门禁)** | **`Ragas / DeepEval` (RAG 与单元测试)** | **`Microsoft PyRIT` (多轮自动红队)** | **`NVIDIA Garak` (漏洞扫描探针)** | **`Azure AI Evaluation SDK`** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **核心专长领域** | **CI/CD 矩阵式 Prompt 对比、确定性断言与 OWASP Agentic 红队扫描** | **RAG 四维核心指标（忠实度、上下文召回、幻觉率）Python 单元测试** | **多步自适应红队攻击智能体（用攻击 LLM 多轮诱导目标 Agent 越狱）** | 大模型版的 `nmap/Metasploit`（内置百种已知编码绕过与注入探针） | 与 Azure AI Foundry / App Insights 打通的云端离线+在线评测套件 |
| **执行开销与速度** | **⭐⭐⭐⭐⭐ 极快（YAML 声明式并发 + 缓存）** | ⭐⭐⭐（默认每个样本串行调多次 LLM，需改造成批量原子量表） | ⭐⭐⭐⭐（针对高风险场景深度渗透） | ⭐⭐⭐⭐⭐（静态特征库极速扫描） | ⭐⭐⭐⭐ |
| **架构师首选适用场景** | **每次 Git PR 必跑的 CI/CD 回归门禁与日常安全基线扫描首选** | **RAG 检索管道调优与黄金问答集（Golden Dataset）回归** | **金融/政务智能体上线前的深度多轮社会工程学与越狱攻防演练** | 基座模型选型时的已知 CVE/越狱模板快速体检 | Azure 全栈团队合规审计报告生成 |

---

## 🏗️ 三、`Promptfoo + PyRIT` 两级 CI/CD 回归门禁与 `4× L40S` 原子量表裁判参考架构（Reference Architecture）

```mermaid
flowchart LR
    PR["研发提交 Prompt / 模型 / RAG 变更 PR"] --> Tier1["1. 第一级: 确定性零成本代码门禁 (Promptfoo CPU · 拦截 65% 断言)<br/>① JSON Schema / SQL AST 语法校验<br/>② 工具调用名与参数精确匹配<br/>③ Garak 已知静态越狱签名扫描"]

    Tier1 -->|"通过格式校验的 35% 语义断言"| Tier2["2. 第二级: 原子量表裁判池 (4× L40S · Qwen3-14B-Judge FP8)<br/>① 块0 固定评分量表 (88% 命中 Radix 缓存)<br/>② 0/1 布尔原子子问题打分 (Spearman r = 0.94)<br/>③ PyRIT 多轮自适应红队攻防 (攻击成功率 ASR 必须 &lt; 1.0%)"]

    Tier2 --> Gate{"14 分钟门禁裁决"}
    Gate -->|"准确率退化 &gt;1% 或红队失守"| Block["⛔ 自动阻断 PR 合并并输出 Badcase Diff"]
    Gate -->|"全绿通过"| Prod["✅ 准予灰度发布上线"]
```

---

## ✅ 四、上线前核对清单（Pre-Production Checklist）

- [ ] **建立至少 `500~1,000` 条由业务专家人工标注的“黄金基准集（`Golden Calibration Set`）”**，上线任何 `14B` 裁判模型前先在黄金集上测算其与人类专家的 Cohen's Kappa / Spearman 相关系数（必须 `≥ 0.90`）；
- [ ] **在做 A/B 两个模型胜率对比（Pairwise Comparison）时，必须跑两次（第一次 `(A, B)`、第二次调换顺序 `(B, A)`）**，只有两次都判同一个模型赢才算真赢，彻底消除裁判模型的位置偏见！
