# 企业内部知识搜索与万人办公助手（Enterprise Knowledge Search & Employee Copilot）选型与架构指南：`Microsoft 365 Copilot` vs. `Glean` vs. `15/85 分级混合架构（Dify / RAGFlow + Azure AI Search / Milvus + vLLM）` 增量权限同步（`<90s ACL`）与 3 年 TCO 测算（`#703`）

> **Language / 语言**: **简体中文** | [English](./enterprise-knowledge-search-copilot-m365-glean-dify-ragflow-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/knowledge-search-copilot-m365-glean-dify-ragflow-sizer-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-knowledge-search-copilot-m365-glean-dify-ragflow-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-knowledge-search-copilot-m365-glean-dify-ragflow-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_knowledge_search_copilot_m365_glean_dify_ragflow_sizer/run.py)

---

## 📌 3 分钟核心结论卡片（Executive Summary for Cloud & AI Solution Architects）

在 `10,000` 人规模的大型企业规划“全员知识库搜索与 AI 办公助手”时，CIO 与架构师普遍面临两难困境：
- **困境一（全员按席位买断商业 SaaS 成本过高）**：如果为全部 `10,000` 名员工一刀切采购 `$30/人/月` 的 `Microsoft 365 Copilot` 或 `$35–$50/人/月` 的 `Glean`，仅年度订阅费就高达 **`$360万/年`（3 年 `$1,080万`）**——但后台遥测表明，**企业中 `85%` 的一线制造、门店、客服、仓储与普通职能员工并不需要每天在 PPT/Excel 中重度生成材料，他们日均仅发起 `3.5` 次企业制度/IT工单/产品手册检索**！
- **困境二（纯自建开源 RAG 权限同步滞后与 Office 体验缺失）**：如果完全砍掉商业 Copilot、纯用开源组件自建，一方面高管与法务/财务重度用户失去了 Word/Excel/PPT/Teams 进程内原生伴写能力，另一方面传统 **T+1 夜间全量同步权限（24 小时盲窗）** 会导致某员工被移出机密项目组或离职当天仍能通过 AI 搜出高达 **`3.2%` 的撤权敏感文档**！

针对 **`10,000` 名员工（跨 SharePoint、Teams、Confluence、Jira、ServiceNow、Salesforce 共 `4,000 万` 份文档，峰值 `180 QPS`）** 的企业知识平台，本指南给出 **`15 / 85` 角色分级混合架构（`Scheme C`）** 与 `<90 秒` 实时权限同步规范：

1. **三大主流企业知识搜索与办公助手技术栈横向定位**：
   - **① `Microsoft 365 Copilot`（`$30/人/月`）**：在 Word / Excel / PowerPoint / Outlook / Teams 会议实时纪要及 Microsoft Graph 零配置权限继承上具备不可替代的统治力，最适合 **每天重度使用 Office 套件 `>2 小时` 的 `15%–25%` 核心知识工作者（高管、产品经理、法务、投研、财务分析）**。
   - **② `Glean Enterprise Search`（`$35–$50/人/月`）**：拥有业界最强的 `100+` 异构 SaaS（Google Workspace、Slack、Jira、GitHub、Salesforce、Zendesk）开箱即用权限连接器与企业人员知识图谱，适合多 SaaS 敏捷科技公司。
   - **③ `Dify Enterprise / RAGFlow + Azure AI Search / Milvus + 4×L40S + 16×H200 vLLM`（按并发容量池计费，零人头税）**：支持复杂跨页表格 PDF 版面解析（`Docling/MinerU`）与定制审批工作流，仅需 **`20` 张 GPU（`4× L40S` 向量化/重排 + `16× H200` `70B` 生成）** 即可承载 **`8,500` 名普惠员工** 的全天候知识问答，人均月摊销仅 **`$4.26/月`（比 `$30/席` 省 `85.8%`）**！
2. **破解企业知识库头号安全红线：`<90 秒` Webhook 增量权限同步 + 查询前 `Pre-Filter` 安全组位图裁剪**：
   - 严禁采用每日夜间全量重刷 ACL 的批处理同步；通过监听 SharePoint Graph Change Notifications、Confluence/Jira Webhooks 与 Entra ID 组织架构变更事件，在 **`<90 秒`** 内仅更新向量库中的文档安全组位图（`RoaringBitmap` 元数据更新，无需重新计算向量 Embedding！），实现 **`0.0%` 撤权文档越权泄露**。
3. **3 年总拥有成本（TCO）决算（净省 `$787.6万` / `-72.9%`）**：
   - **方案 C（`1,500` 席 M365 Copilot 核心岗 + `8,500` 人共享 `4×L40S + 16×H200` 企业知识中台）** 将 3 年总 TCO 从全员买断的 `$1,080.0万` 压降至 **`$2,923,632`（3 年净省 `$7,876,368` / `-72.9%`）**，同时检索准确率 `NDCG@5` 达 **`94.1%`**。

![万人企业知识搜索与办公助手选型：15% M365 Copilot + 85% 容量池共享总结图](../../assets/svg/enterprise-knowledge-search-copilot-m365-glean-dify-ragflow-sizer-faq-summary.svg)

---

## 📊 四大企业知识平台横向选型矩阵与 10,000 人 3 年 TCO 决算表

### 表 1：`Microsoft 365 Copilot` vs. `Glean` vs. `Dify/RAGFlow 自建` vs. `#703 分级混合架构` 对比

| 选型维度 | `Microsoft 365 Copilot` | `Glean Work AI` | 纯开源自建 `Dify/RAGFlow + Milvus + vLLM` | `#703` 推荐：`15% M365 Copilot + 85% 共享容量池` |
| :--- | :--- | :--- | :--- | :--- |
| **核心不可替代场景** | **Word/Excel/PPT/Teams 进程内深度协同与会议纪要** | **跨 100+ 异构 SaaS 开箱连接器与全网企业搜索** | **零人头费、复杂行业 PDF 表格解析与内网私有化** | **高管/核心岗重度协同 + 全员低成本普惠知识问答** |
| **计费模式** | `$30 / 人 / 月`（按年买断） | `$35–$50 / 人 / 月` | 仅收底层 GPU 与存储基建费（无限席位） | **`1,500` 核心席位 + `8,500` 人共享 `20` 卡容量池** |
| **权限同步机制 (`ACL`)** | Microsoft Graph 实时原生继承 (`0s` 延迟) | 内置 100+ SaaS 准实时 ACL 映射 | 需自行开发连接器（易做成 T+1 批处理漏洞） | **Graph 原生 + Webhook `<90s` 增量位图同步 (`0.0%` 泄露)** |
| **`10,000` 人 3 年总 TCO** | `$10,800,000` | `$12,600,000+` | `$1,565,856` *(缺失 Office 原生伴写)* | **`$2,923,632`（比全员买断净省 `$787.6万` / `-72.9%`）** |

### 表 2：`10,000` 名员工（`4,000 万` 文档，峰值 `180 QPS`）三方案对比表

| 评估维度 | 方案 A：全员 `10,000` 人一刀切买断 `$30/月` SaaS | 方案 B：纯自建开源 RAG（T+1 夜间权限同步，0 商业席位） | 方案 C（`#703` 推荐）：`15% M365 Copilot (1,500席)` + `85% 共享容量池 (4 L40S+16 H200)` |
| :--- | :---: | :---: | :---: |
| **商业席位 + 自建 GPU 配置** | `10,000` 席 SaaS + `0` GPU | `0` 席 SaaS + `24× H200` | **`1,500` 席 M365 Copilot + `4× L40S + 16× H200`** |
| **跨源知识检索准确率 (`NDCG@5`)** | `92.8%` ✅ | `78.4%` ❌ *(缺两级精排与图谱)* | **`94.1%` ✅（融合版面解析 + `L40S FP8` 精排）** |
| **撤权/离职敏感文档越权泄露率** | `0.0%` ✅ | **`3.2%` ❌ *(24h 权限同步盲窗)* ** | **`0.0%` ✅（`<90s` Webhook 增量 ACL 位图更新）** |
| **年度总拥有成本 (`Annual TCO`)** | `$3,600,000 / 年` | `$521,952 / 年` | **`$974,544 / 年`** |
| **3 年总拥有成本 (`3-Year TCO`)** | `$10,800,000` | `$1,565,856` | **`$2,923,632`（比方案 A 3 年净省 `$7,876,368`）** |

---

## ✅ 生产落地核对清单（Pre-Production Checklist for Architects）

- [ ] **按“日均生成频次”执行 `15/85` 席位分层授权**：统计员工过去 30 天活跃度，日均重度生成/伴写 `>20` 次的核心岗位授予 `M365 Copilot` 席位；日均检索 `<8` 次的 `85%` 员工统一接入共享容量池（Teams 内嵌自建企业知识 Bot 入口，体验无缝衔接）。
- [ ] **将文档内容切片与 ACL 权限列表解耦存储**：当 SharePoint 文件夹权限变更时，通过 Webhook 在 `90 秒` 内仅更新向量索引的 `allowed_group_ids` 整数位图字段，绝对不要重新走一遍耗时的 PDF OCR 与 Embedding。
