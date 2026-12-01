# 企业财富管理、投研分析与客户投顾智能体选型（`商业金融终端 AI` vs `FactSet + 公有云 PTU` vs `混合 XBRL/Tick 引擎 + 4×L40S + 12×H200 MiFID II / SEC 适当性门禁 Agent`）精算指南

> **关联导航**：[English Version](./enterprise-wealth-management-investment-research-mifid2-advisory-sizer-faq.en.md) · [H5 交互精学页](../h5/wealth-management-investment-research-mifid2-advisory-sizer-lab.html) · [HTML 交互容量计算器](../reports/enterprise-wealth-management-investment-research-mifid2-advisory-sizer.html) · [7-Card 4:5 测评报告](../reports/enterprise-wealth-management-investment-research-mifid2-advisory-sizer-cards.html) · [可复现实验](../../experiments/enterprise_wealth_management_investment_research_mifid2_advisory_sizer/run.py)

![Enterprise Wealth Management & MiFID II Advisory Selection Summary](../../assets/svg/enterprise-wealth-management-investment-research-mifid2-advisory-sizer-faq-summary.svg)

---

## 一、 核心结论卡片（3 分钟速读）

| 评估维度 | 商业金融终端 AI + 按席位投顾插件（`$160/投顾/月` + 终端授权） | 金融行情源（FactSet/S&P）+ 公有云 PTU 直接问答 | **混合 `XBRL/Tick` 引擎 + `4×L40S` + `12×H200` + `MiFID II / SEC 206(4)-1` 适当性门禁** |
| :--- | :--- | :--- | :--- |
| **3 年总 TCO（`1,500` 名投顾 · `25 万` 高净值客户 · `$1,800 亿` AUM）** | `$8.64M` | `$5.92M` | **`$1.88M`（节省 `$6.76M` / `-78.2%`）** |
| **财报电话会 + 10-K/年报跨表深度投研纪要生成耗时** | `8.5 min` | `6.2 min` | **`3.2 min`（较人工 `270 min` 缩短 `98.8%`）** |
| **财务比率（EBITDA / 自由现金流 / 久期）计算准确率** | `91.2%` | `88.6%` | **`99.8%`（`XBRL` 单元格直查 + Python 沙箱计算）** |
| **违反客户风险承受等级推荐率（Suitability Breach）** | `1.4%` | `3.2%`（严重合规事故） | **`0.0%`（确定性 `KYC Risk-Tier ≤ Product Risk` 策略门禁）** |
| **`SEC Marketing Rule 206(4)-1` / `FINRA 2210` 审计溯源** | 部分引用 | 自由文本无保底校验 | **`100%` 绑定 `XBRL` 报表单元格坐标 + 强制免责声明注入** |

**一句话架构师裁决**：
在管理 `$1,800 亿` 资产（AUM）、拥有 `1,500` 名持牌理财顾问（RM/FA）的私人银行与券商财富管理平台中，**绝对禁止让大模型用自由文本心算财务比率，也绝对禁止让 LLM 向稳健型（`R2`）客户推荐高波动衍生品（`R4/R5`）或输出未经核验的历史收益率承诺**。最佳生产架构是 **“结构化 XBRL/行情底座 + `4× L40S` 投研精排 + `12× H200` 投顾生成池 + 确定性 `MiFID II / SEC 206(4)-1` 适当性硬门禁”**：所有财务指标由 `ClickHouse` 直接读取官方 `XBRL` 报表标签并经 Python 公式计算后注入 Prompt，所有推荐标的先经过确定性策略引擎过滤（`Product.RiskRating <= Client.KYCRiskTier`），实现 **`0.0%` 适当性违规**、**`99.8%` 财务数据准确率**，并将 3 年总 TCO 压降至 **`$1.88M`（立省 `$6.76M` / `-78.2%`）**。

---

## 二、 端到端系统参考架构（Mermaid）

```mermaid
flowchart LR
    A["投顾/分析师请求 (1,500 席位)<br/>季报解读 / 资产组合再平衡建议"] --> B["Gate 1: 确定性 KYC 适当性预过滤<br/>锁死 Product.Risk <= Client.KYCRiskTier"]
    C["SEC EDGAR XBRL 财报库 + 实时行情 Tick"] --> D["Stage 2: ClickHouse XBRL 确定性财务算子<br/>零幻觉计算毛利率 / EV/EBITDA / 夏普比率"]
    B --> E["Stage 3: 4× L40S 研报与电话会纪要精排"]
    D --> F["Stage 4: 12× H200 投研与投顾生成池<br/>Qwen2.5-72B-FP8 (3.2min 生成全套投顾书)"]
    E --> F
    F --> G["Gate 2: SEC 206(4)-1 / FINRA 2210 合规校验<br/>100% 绑定 XBRL 单元格坐标 · 0.0% 适当性违规"]
```

---

## 三、 生产落地 Checklist
- [ ] **结构化财报严禁走纯 PDF OCR**：上市企业季报/年报优先解析官方 `XBRL / iXBRL` 结构化标签入库，确保会计科目口径 `100%` 精确。
- [ ] **前置客户风险等级硬过滤（Pre-Retrieval Suitability Filter）**：不满足客户 `KYC` 风险等级与投资期限的产品在进入 LLM 上下文前直接物理剔除。
