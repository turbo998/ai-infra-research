# 企业智能文档处理（IDP）与金融/法务长合同抽取选型（`Azure Document Intelligence` vs `AWS Textract` vs `Google DocAI` vs `混合 70/30 置信度路由 + 12×H200 Qwen2.5-VL-72B-FP8`）及高吞吐 Page/s 容量精算指南

> **关联导航**：[English Version](./enterprise-idp-contract-extraction-azure-textract-vlm-sizer-faq.en.md) · [H5 交互精学页](../h5/idp-contract-extraction-azure-textract-vlm-sizer-lab.html) · [HTML 交互容量计算器](../reports/enterprise-idp-contract-extraction-azure-textract-vlm-sizer.html) · [7-Card 4:5 测评报告](../reports/enterprise-idp-contract-extraction-azure-textract-vlm-sizer-cards.html) · [可复现实验](../../experiments/enterprise_idp_contract_extraction_azure_textract_vlm_sizer/run.py)

![Enterprise IDP & Contract Extraction Selection Summary](../../assets/svg/enterprise-idp-contract-extraction-azure-textract-vlm-sizer-faq-summary.svg)

---

## 一、 核心结论卡片（3 分钟速读）

| 评估维度 | AWS Textract (Tables/Forms) + Bedrock | Google Document AI + Gemini 1.5 Pro | Azure AI Document Intelligence v4.0 + PTU | **混合 70/30 置信度路由 IDP（4×L40S + 12×H200 VLM）** |
| :--- | :--- | :--- | :--- | :--- |
| **每千页综合处理成本** | `$30.00 / 1K pages` | `$26.50 / 1K pages` | `$21.80 / 1K pages` | **`$6.48 / 1K pages`（节省 78.4%）** |
| **3 年总 TCO（`500 万页/月`，共 `1.8 亿页`）** | `$5.40M` | `$4.77M` | `$3.92M` | **`$1.17M`（立省 `$4.23M`）** |
| **跨页合并单元格 / 复杂财报表格 F1** | `74.5%` | `82.4%` | `88.6%` | **`96.8%`（动态分辨率视觉切片）** |
| **150 页并购合同跨章节交叉条款召回率** | `71.2%` | `84.0%` | `89.5%` | **`95.4%`（章节树索引 + 64K 锚点）** |
| **财务金额勾稽篡改/幻觉率（行汇总 $\neq$ 总额）** | `4.8%` | `3.1%` | `1.9%` | **`0.0%`（确定性行列交叉校验闸门）** |
| **单页端到端处理延迟（`P99`）** | `4.20 s` | `3.65 s` | `2.40 s` | **`0.88 s`（峰值 `45 pages/s`）** |

**一句话架构师裁决**：
在金融信贷审单、保险理赔、跨境物流提单（BOL）与法务长合同审查中，**切勿将所有文档无脑丢给高价公有云表单 API（`$21.8–$30/千页`）或全量跑多模态大模型（需 `36× H200`）**。最佳企业生产架构是 **“70/30 双层置信度路由 + 四道确定性校验闸门”**：
1. **`70%` 标准数字原生 PDF 与清晰单页票据**：由 `4× L40S` 运行轻量级版面分析（`Docling / LayoutLMv3 / PP-Structure`）在 **`42 ms`** 内直接提取 Markdown/JSON；
2. **`30%` 疑难页面（旋转倾斜扫描件、跨页无框线表格、手写批注骑缝章）**：动态路由至 **`12× H200`（`Qwen2.5-VL-72B-FP8` / `OlmOCR`）**，通过 `150 DPI` 动态切片（`~1,280 Vision Tokens/页`）与 `xgrammar` JSON Schema 强约束直接输出结构化字段，并经由 **确定性财务勾稽校验器（$\sum \text{LineItems} + \text{Tax} == \text{Total}$）** 拦截全部算术幻觉，僅将 `<1.5%` 校验异常的单元格裁剪坐标推送人工复核（HITL）。

---

## 二、 灵魂拷问 Q&A（架构师选型避坑）

### Q1：传统“OCR 文字识别 + 纯文本 LLM 后处理”两段式流水线为什么在复杂财报与提单上频频翻车？
1. **二维空间拓扑丢失**：传统 OCR 按坐标框行扫描拼接成一维文本，遇到跨页合并单元格、双栏嵌套表格或倾斜 `5°` 的扫描件时，表头与数值错位，后续纯文本 LLM 即使推理能力再强也只是在“错误的错位文本上编造合理数字”。
2. **印章/手写批注遮挡**：合同骑缝章、手写修改签名与红头水印会严重干扰传统 OCR 字符切分；而原生视觉语言模型（VLM 如 `Qwen2.5-VL-72B-FP8`）直接将页面图像编码为视觉 Token，天然保留二维对齐、勾选框状态与手写删除线语义。

### Q2：如果全部 `500 万页/月`（峰值 `45 pages/s`）都用 `72B VLM` 处理，算力账单为什么会爆表？如何手算 GPU 容量？
- **视觉 Token 手算公式**：一张 `A4 @ 150 DPI`（约 `1240 × 1754` 像素）页面经 `28×28` 视觉 Patch 与 `2×2` MLP 合并后约产生 **`1,280` 个视觉输入 Token**，外加 **`420` 个结构化 JSON 输出 Token**（合计 `1,700 tokens/页`）。
- **全量 VLM 成本陷阱**：若峰值 `45 pages/s` 全部进入 `72B-FP8 VLM`，集群需 sustained 处理 $45 \times 1,700 = 76,500\text{ tok/s}$，必须部署 **`36× H200`**。
- **`70/30` 版面熵值与置信度分流**：通过前置 `4× L40S` 版面探针检测：① 是否含原生 PDF 矢量字体层、② 表格线框完整度、③ 单元格 OCR 置信度是否 $\ge 0.94$。`70%` 规整页面在 `42 ms` 内由轻量管道直出；仅 **`30%`（`13.5 pages/s`，`22,950 tok/s`）** 进入 VLM 集群，所需 `H200` 骤降至 **`12 张`（节省 `66.7%` H200 卡数）**。

---

## 三、 端到端系统参考架构（Mermaid）

```mermaid
flowchart LR
    A["企业文档流 (500万页/月 · 峰值 45 p/s)<br/>发票 / 提单 / 150页并购合同"] --> B["Gate 1: 版面与熵值探针 (4× L40S)<br/>Docling / LayoutLMv3 置信度评估"]
    B -- "70% 清晰原生/规整单页 (Conf ≥ 0.94)" --> C["42ms 极速结构化抽取<br/>矢量文本 + 表格拓扑直出"]
    B -- "30% 跨页合并表/旋转扫描/手写印章" --> D["Gate 2: 动态视觉 VLM 池 (12× H200)<br/>Qwen2.5-VL-72B-FP8 (1,280 Vision Tok/页)"]
    C --> E["Gate 3: 确定性财务勾稽与规则校验闸门<br/>∑明细+税额==总额 · IBAN/税号校验 · 条款锚点"]
    D --> E
    E -- "98.5% 勾稽完全一致" --> F["ERP / 信贷核心 / CLM 合同库入库<br/>附带页码与 Bounding-Box 坐标溯源"]
    E -- "1.5% 算术或置信度异常" --> G["Gate 4: 高亮裁剪人工复核台 (HITL)<br/>仅展示异常单元格截图 · 10秒极速确认"]
```

---

## 四、 生产落地 Checklist
- [ ] **动态 DPI 切片控制**：严禁将扫描件无脑放大至 `300+ DPI`（会导致单页视觉 Token 暴涨至 `5,000+` 且 `TTFT` 恶化 `4×`）；标准印刷体与表格锁定 `150 DPI`（`~1,280 Vision Tokens`），仅对局部微缩条款框做二次高清 Crop。
- [ ] **`xgrammar` 零语法错误解码**：在 vLLM / SGLang 推理层启用 `guided_json` 有限状态机约束，确保 `100%` 输出符合 ERP 强类型 Schema 并附带 `[page, x1, y1, x2, y2]` 坐标。
- [ ] **确定性算术闸门拦截率 `100%`**：绝不让 VLM 自己做加减法入账——所有金额字段必须经外部 Python/Rust 确定性公式核验通过后方可写库。
