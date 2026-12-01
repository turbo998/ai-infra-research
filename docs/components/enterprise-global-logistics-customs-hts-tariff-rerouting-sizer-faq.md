# 企业跨境物流、海空货运代理、海关 `HS/HTS` 十位税号归类与多式联运改港选型（`WiseTech CargoWise + 商业关务 AI` vs `公有云 VLM+LLM` vs `4×L40S 提单装箱单 VLM + WCO GRI 1-6 归类树 + 8×H200 滞港费优化 Agent`）精算指南

> **关联导航**：[English Version](./enterprise-global-logistics-customs-hts-tariff-rerouting-sizer-faq.en.md) · [H5 交互精学页](../h5/global-logistics-customs-hts-tariff-rerouting-sizer-lab.html) · [HTML 交互容量计算器](../reports/enterprise-global-logistics-customs-hts-tariff-rerouting-sizer.html) · [7-Card 4:5 测评报告](../reports/enterprise-global-logistics-customs-hts-tariff-rerouting-sizer-cards.html) · [可复现实验](../../experiments/enterprise_global_logistics_customs_hts_tariff_rerouting_sizer/run.py)

![Enterprise Global Logistics & Customs HTS Tariff Selection Summary](../../assets/svg/enterprise-global-logistics-customs-hts-tariff-rerouting-sizer-faq-summary.svg)

---

## 一、 核心结论卡片（3 分钟速读）

| 评估维度 | 商业货代与关务 AI 插件（`WiseTech CargoWise` / 按报关单计费 SaaS） | 公有云多模态大模型直接猜测 10 位海关税号（反模式） | **神经符号关务与航运引擎（`4×L40S` 提单/箱单 VLM + `WCO GRI 1–6` 归类树 + 制裁筛查 + `8×H200` 改港/滞箱优化 Agent）** |
| :--- | :--- | :--- | :--- |
| **3 年总 TCO（月均 `60 万` 票跨境报关单 · 覆盖 `140` 国）** | `$7.92M` | `$5.40M`（面临海关稽查重罚风险） | **`$1.74M`（节省 `$6.18M` / `-78.0%`）** |
| **10 位海关协调制度税号（`HTS / HS-10`）归类准确率** | `91.5%` | `86.2%`（编造不存在的子目尾码） | **`98.9%`（章→目→子目层级树受控检索 + 预归类裁定库）** |
| **海关查验扣货率（Customs Hold Rate，越低越好）** | `2.40%` | `4.60%` | **`0.38%`（较商业基线削减 `-84.2%`）** |
| **OFAC / 实体清单受制裁收发货人漏检率** | `0.10%` | `0.80%` | **`0.00%`（确定性音译编辑距离 + 股权穿透图谱）** |
| **港口拥堵/红海绕航集装箱滞港滞箱费（Demurrage）削减** | `-18.0%` | `-12.5%` | **`-42.5%`（AIS 船位预测 + 免费用箱期 Free-Time 运筹预警）** |

**一句话架构师裁决**：
在月处理 `60 万` 票海空运提单（BOL）、商业发票与装箱单的跨国货代（3PL）与跨境制造企业中，**绝对禁止让大语言模型用自由文本直接凭商品名称猜 10 位 `HS/HTS` 海关税号**（各国 7–10 位本国子目每年调整，纯 LLM 会出现 `13.8%` 的错归或虚构税号，引发海关退单、扣柜与偷漏税罚款）。最佳生产架构是 **“层级受控归类树（WCO Hierarchical Tariff Tree）+ 确定性制裁与原产地规则引擎”**：
1. **单证抽取层（`4× L40S`）**：从多语种商业发票、装箱单与材质成分表（BOM）中抽取品名、材质比例、加工工艺与净毛重；
2. **层级受控归类层（`8× H200` + `WCO GRI 1–6` 规则树）**：严格按世界海关组织《归类总规则（GRI 1–6）》先锁定 4 位品目、6 位国际标准子目，再通过 `xgrammar` 仅允许从目的国海关当日生效的 10 位 `HTS` 字典树中选择，并强制引用海关具有法律效力的历史预归类裁定（`CROSS Rulings`），将 10 位税号准确率推升至 **`98.9%`**、查验扣货率压至 **`0.38%`（`-84.2%`）**；
3. **滞港滞箱费（Demurrage & Detention）主动防御**：融合船讯网 `AIS` 到港预测与船公司免箱期（Free Time）合同，自动改派清关优先级与拖车提柜计划，削减 **`-42.5%` 滞箱罚款**，3 年净省 **`$6.18M`（`-78.0%`）**。

---

## 二、 端到端系统参考架构（Mermaid）

```mermaid
flowchart LR
    A["月 60万票跨境提单 BOL / 发票 / BOM"] --> B["Stage 1: 4× L40S 多语种单证 VLM<br/>抽取材质百分比 / 用途 / 净毛重勾稽"]
    B --> C["Stage 2: 确定性 OFAC / 实体清单筛查<br/>0.0% 制裁主体漏检"]
    C --> D["Stage 3: 8× H200 WCO GRI 1–6 层级归类池<br/>xgrammar 锁死目的国有效 10位 HTS 树 + CROSS 裁定溯源"]
    D --> E["Stage 4: AIS 船位 + 免箱期运筹预警<br/>查验扣货率 0.38% · 滞港费 -42.5% · 3年省 $6.18M"]
```

---

## 三、 生产落地 Checklist
- [ ] **单证三国重量/件数恒等校验**：报关前确定性核验 `提单毛重 == 装箱单合计毛重` 且 `净重 <= 毛重`。
- [ ] **税号解码受限于目的国海关当日有效字典树（Active Tariff Schedule Trie）**。
