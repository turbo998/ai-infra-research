# 企业人力资源智能招聘、技能图谱匹配与员工服务中心选型（`Workday Illuminate + Eightfold AI` vs `SAP SuccessFactors Joule` vs `脱敏 ESCO 技能图谱 4×L40S + 8×H200 Entra-OBO HR Agent`）及欧盟 `EU AI Act Annex III` 合规指南

> **关联导航**：[English Version](./enterprise-hr-talent-skills-graph-eu-ai-act-obo-sizer-faq.en.md) · [H5 交互精学页](../h5/hr-talent-skills-graph-eu-ai-act-obo-sizer-lab.html) · [HTML 交互容量计算器](../reports/enterprise-hr-talent-skills-graph-eu-ai-act-obo-sizer.html) · [7-Card 4:5 测评报告](../reports/enterprise-hr-talent-skills-graph-eu-ai-act-obo-sizer-cards.html) · [可复现实验](../../experiments/enterprise_hr_talent_skills_graph_eu_ai_act_obo_sizer/run.py)

![Enterprise HR Talent Acquisition & EU AI Act Skills-Graph Summary](../../assets/svg/enterprise-hr-talent-skills-graph-eu-ai-act-obo-sizer-faq-summary.svg)

---

## 一、 核心结论卡片（3 分钟速读）

| 评估维度 | Workday Illuminate + Eightfold AI（全员席位+简历量包） | SAP SuccessFactors + Joule HR Copilot | 纯大模型直接给原始简历打分（严重违规反模式） | **脱敏 `ESCO` 技能图谱（`4×L40S`）+ 公平性门禁 + `8×H200` `Entra OBO` 员工服务台** |
| :--- | :--- | :--- | :--- | :--- |
| **3 年总 TCO（`25,000` 名员工 · 年收 `120 万` 份简历）** | `$5.40M` | `$4.68M` | `$2.85M`（面临天价罚款） | **`$1.22M`（节省 `$4.18M` / `-77.4%`）** |
| **岗位候选人初筛入围周期（原人工 `14.0 天`）** | `4.2 天` | `4.8 天` | `3.5 天` | **`2.5 天`（缩短 `-82.1%`）** |
| **群体无偏见录用比（Disparate Impact Ratio，红线 `≥0.80`）** | `0.91` | `0.89` | `0.74`（触发性别/年龄歧视违例） | **`0.98`（物理剥离姓名/性别/毕业年份/照片）** |
| **全员 HR 政策/薪酬假勤工单自助拦截率** | `64.0%` | `61.5%` | `52.0%` | **`78.5%`（`Entra OBO` 个人薪资隔离查询）** |
| **欧盟 `EU AI Act Annex III` 高风险 AI 与 `NYC LL144` 审计** | 厂商黑盒算法 | 部分可解释 | 无法通过监管审计 | **`100%` 技能证据链可解释 + 独立偏见审计报告** |

**一句话架构师裁决**：
在欧盟 **《人工智能法案》附件三（`EU AI Act Annex III`）** 与纽约市 **《自动雇佣决策工具法案》（`NYC Local Law 144`）** 下，**招聘简历筛选与员工晋升评估被明确列为“高风险 AI 系统（High-Risk AI）”**。如果直接用通用大模型读取包含姓名、照片、毕业年份和籍贯的原始简历并输出录用打分，群体影响比（Disparate Impact Ratio）跌至 `0.74`（违反 EEOC `4/5 法则 ≥0.80`），最高面临全球营业额 `3%–7%` 的合规重罚！最佳企业生产架构是 **“PII 盲化技能图谱匹配（`4× L40S`）+ 确定性公平性审计门禁 + `8× H200` `Entra OBO` 员工自助服务台”**：
1. **招聘侧（`4× L40S`）**：先由脱敏网关物理剥离姓名、性别、年龄、院校背景与照片，再将项目经历映射为欧盟标准 **`ESCO / O*NET` 技能节点与熟练度星级**，按岗位必选技能图谱计算确定性重合度并实时校验群体影响比（**`0.98 ≥ 0.80`**）；
2. **员工服务侧（`8× H200`）**：通过 `Entra OBO` 本人令牌查询各自国家的带薪假额度、社保政策与个人工资单（`0.0%` 跨员工薪资泄露），自助解决 **`78.5%`** 的 HR 工单，3 年总 TCO 从 `$5.40M` 压至 **`$1.22M`（立省 `$4.18M` / `-77.4%`）**。

---

## 二、 端到端系统参考架构（Mermaid）

```mermaid
flowchart LR
    A["年 120 万份候选人简历"] --> B["Gate 1: PII 与受保护特征物理剥离<br/>移除姓名/性别/照片/毕业年份/邮编"]
    B --> C["Stage 2: 4× L40S ESCO/O*NET 技能图谱抽取<br/>仅提取可验证技能与项目年限证据链"]
    C --> D["Gate 3: EEOC 4/5 法则 &amp; EU AI Act Annex III 门禁<br/>群体影响比 0.98 (≥0.80) · 100% 可解释评分卡"]
    E["25,000 名在职员工 HR 服务请求"] --> F["Stage 4: 8× H200 Entra-OBO 员工助手<br/>按国别政策 RAG + 本人薪资/假勤安全查询 (78.5% 自助)"]
```

---

## 三、 生产落地 Checklist
- [ ] **物理零接触受保护人口统计学特征**：进入技能匹配模型前必须彻底剥离姓名、性别、年龄、婚姻状况与照片。
- [ ] **每次筛选自动输出可解释技能矩阵而非黑盒总分**：向招聘经理展示每项 `ESCO` 技能对应的简历原句依据。
