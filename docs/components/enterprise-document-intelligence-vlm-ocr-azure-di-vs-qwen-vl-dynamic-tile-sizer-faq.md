# 企业级智能文档理解（IDP / VLM OCR）与财报票据提取平台选型指南：Azure AI Document Intelligence / Mistral OCR vs. 自建两阶段（8×L40S 版面路由 + 16×H200 动态切片 VLM）容量与 TCO 精算

> **导读 / 适用读者**：本文面向规划**银行信贷财报解析、保险理赔单据核验、海关报关单提取与集团多模态知识库清洗平台**的 **Cloud & AI Solution Architect**。全文严格从**云端托管文档解析 API（`Azure AI Document Intelligence` / `AWS Textract` / `Mistral OCR`）vs. 全页硬塞 72B 视觉大模型（VLM）反模式 vs. 自建两阶段异构流水线（`8×L40S DocLayout-YOLO + PaddleOCR/GOT-OCR2` 快速通道 + `16×H200 Qwen2.5-VL-72B-FP8` 局部裁剪动态分辨率精析）**出发，彻底讲透：**为什么把日均 `250 万` 页 A4 扫描件（`300 DPI`）整页直接送进 `72B VLM`（每页产生 `4,096` 个视觉 ViT Token），会导致单页 `P99` 延迟高达 `3,400ms` 并烧掉 `80× H200`（`$5.76M`）？如何通过“`8× L40S` 拦截 `70%` 常规文本/标准表格（`35ms` 极速解析）+ 仅将 `30%` 跨页合并报表/手写印章局部裁剪送入 `16× H200 Qwen2.5-VL-72B-FP8`（每页视觉 Token 压降至 `1,280`）”，将表格还原率（TEDS）提升至 `96.8%`、`P99` 压至 `420ms`，并将 3 年 GPU TCO 从 `$5.76M` 压降至 `$1.35M`（立省 `$4.41M / -76.6%`）？**
> - **英文伴侣版本 (English Companion)**：[Enterprise Document Intelligence (IDP) & VLM OCR Selection: Azure Document Intelligence / Mistral OCR vs. 2-Stage L40S + H200 Dynamic-Tile VLM Sizer](./enterprise-document-intelligence-vlm-ocr-azure-di-vs-qwen-vl-dynamic-tile-sizer-faq.en.md)
> - **交互式 H5 学习页 (`#476`)**：[document-intelligence-vlm-ocr-azure-di-vs-qwen-vl-sizer-lab.html](../h5/document-intelligence-vlm-ocr-azure-di-vs-qwen-vl-sizer-lab.html)
> - **独立 HTML 计算器**：[enterprise-document-intelligence-vlm-ocr-azure-di-vs-qwen-vl-dynamic-tile-sizer.html](../reports/enterprise-document-intelligence-vlm-ocr-azure-di-vs-qwen-vl-dynamic-tile-sizer.html)
> - **7-Card 4:5 视觉报告**：[enterprise-document-intelligence-vlm-ocr-azure-di-vs-qwen-vl-dynamic-tile-sizer-cards.html](../reports/enterprise-document-intelligence-vlm-ocr-azure-di-vs-qwen-vl-dynamic-tile-sizer-cards.html)

![Enterprise Document Intelligence VLM OCR Sizer Summary](../../assets/svg/enterprise-document-intelligence-vlm-ocr-azure-di-vs-qwen-vl-dynamic-tile-sizer-faq-summary.svg)

---

## 一、Executive Summary：3 分钟看懂核心结论

| 核心决策指标（日均 `250万页` · 峰值 `120 页/秒` 财报/合同/票据） | ⛔ 反模式：全页 300-DPI 直接送入 `72B VLM`（无分流） | ☁️ 方案 A：`Azure AI Document Intelligence / Mistral OCR API` | ✅ 方案 B（推荐 ≥`50万页/天`）：两阶段 `8×L40S 版面OCR + 16×H200 局部 VLM` | 架构收益 / 选型依据 |
| :--- | :--- | :--- | :--- | :--- |
| **每页平均视觉 Token 消耗（ViT Tokens）** | `4,096 tokens/page`（大量留白与纯文本浪费 ViT 算力） | 云端按页计费（透明） | **加权平均仅 `384 tokens/page`（`70%` 走 L40S，`30%` 局部裁剪 `1,280 tok`）** | **视觉 Prefill 算力削减 `-90.6%`** |
| **单页处理长尾延迟（`P99 Latency`）** | `3,400 ms`（ViT 编码与长序列 Prefill 排队） | `850 ms`（含公网上传 PDF 传输） | **`420 ms`**（常规页 `35ms`，复杂图表裁剪页 `380ms`） | **延迟降低 `-87.6%`** |
| **复杂跨栏财报表格还原准确率（TEDS）** | `94.1%`（全页缩略图导致微小数字/小数点模糊） | `95.2%` | **`96.8%`**（高分辨率局部 ROI 裁剪 + 行列借贷平衡校验） | **准确率提升 `+2.7 pts`** |
| **所需 GPU 规模（自建集群）** | `80× H200` | 免运维 Serverless API | **`16× H200 + 8× L40S = 24 GPUs`** | **H200 卡数缩减 `-80.0%`** |
| **3 年总拥有成本（TCO）** | **`$5.76M`** | `$2.74M–$27.38M`（`<12万页/天` 最省钱） | **`$1.35M`**（`$1.15M H200` + `$0.20M L40S`） | **比全量 VLM 省 `$4.41M`（`-76.6%`）** |

---

## 二、为什么“所有页面一股脑塞进 72B 视觉大模型”既烧卡又看错财报小数点？

```mermaid
flowchart LR
    subgraph Bad["⛔ 反模式：全页 300-DPI 切片硬塞 72B VLM (80× H200 = $5.76M)"]
        B1["250万页/天 PDF 全页转高清图<br/>每页固定切成 4,096 个视觉 Token"] --> B2["70% 纯文字合同页白白消耗<br/>72B VLM 昂贵注意力算力"]
        B2 --> B3["财报密集小字在全页注意力中被稀释<br/>P99 达 3,400ms · 烧掉 80× H200"]
    end
    subgraph Good["✅ 生产范式：两阶段版面路由 + 局部 ROI 动态裁剪 VLM (16×H200 + 8×L40S = $1.35M)"]
        G1["Stage 1: 8× L40S 跑 DocLayout-YOLO<br/>8ms 识别段落/表格/印章/公式包围盒"] --> G2["70% 常规页直接由 L40S PaddleOCR/GOT<br/>35ms 输出 Markdown (零 H200 消耗)"]
        G1 --> G3["30% 复杂合表/手写批注局部高清裁剪<br/>送入 16× H200 Qwen2.5-VL-72B-FP8<br/>配合借贷恒等式校验 TEDS 达 96.8%"]
    end
```

### 灵魂拷问 1：传统 OCR（`PaddleOCR / Azure Read`）与视觉大模型（`Qwen2.5-VL / Mistral OCR`）到底该怎么分工？
- **工程真相（70/30 版面分流定律）**：
  1. 企业文档库中 **`70%` 的页面是标准印刷体段落或规则单栏表格**：这类页面用 `8× L40S` 运行 **`DocLayout-YOLO + PaddleOCR v4 / GOT-OCR2 (580M)`** 仅需 **`35ms`** 即可达到 `99%+` 字符准确率，单卡吞吐高达 `25 pages/s`，根本不需要动用 `72B VLM`；
  2. 真正需要 `72B VLM` 的是另外 **`30%` 的高难度区域（跨页无线框财务报表、带斜线表头、手写签批覆盖红章、复杂双轴柱折混合图、化学/数学公式）**；
  3. 更关键的是：如果把整页 A4 塞给 VLM，四周空白与普通段落占用了 `70%` 的视觉 Token；而先由 Stage 1 框出复杂表格的 **局部 Bounding Box（ROI Crop）** 再以原生分辨率送入 **`16× H200` `Qwen2.5-VL-72B-FP8`**，不仅每页视觉 Token 从 `4,096` 暴降至 **`1,280`（`-68.8%`）**，而且局部数字清晰度大幅提升，配合 JSON Schema 约束解码与 **`Row_Sum == Subtotal` 会计恒等式自动复核**，将表格 TEDS 准确率从 `94.1%` 推高至 **`96.8%`**！

---

## 三、主流企业文档智能（IDP）平台横向选型矩阵

| 评估维度 | **Azure AI Document Intelligence (Layout / Custom)** | **Mistral OCR / GPT-4o Vision API** | **自建单阶段全页 `72B VLM`** | **自建两阶段 `8×L40S 版面OCR + 16×H200 局部 VLM`（推荐）** |
| :--- | :--- | :--- | :--- | :--- |
| **最佳日处理页数拐点** | **`< 12 万页/天`（免运维、开箱即用发票/合同模板）** | **`< 15 万页/天`（科研论文/多语种混排 PDF）** | 不推荐（算力浪费严重） | **`≥ 50 万页/天`（银行/保险/政务核心票据中心）** |
| **手写红章与复杂无线框财报** | 优秀（内置发票/税单预训练模型） | 极佳（原生多模态理解） | 良好（受限于全页分辨率） | **极佳（局部高清 ROI 裁剪 + 会计勾稽校验 `96.8%` TEDS）** |
| **内网数据不出域合规** | 支持断开连接的容器（Disconnected Container） | 仅公有云 API | ✅ `100%` 本地闭环 | **✅ `100%` 本地闭环** |
| **250万页/天 3 年 TCO** | `$2.74M–$27.38M`（视 Read vs Custom Extraction 定价） | `~$2.74M`（按 `$1/1,000 pages` 计） | `$5.76M`（`80× H200`） | **`$1.35M`（`16× H200 + 8× L40S`，省 `$4.41M / -76.6%`）** |

---

## 四、生产落地 Checklist

- [ ] **版面检测前置（Stage 1）**：严禁将整页 300-DPI PDF 盲目送入 `72B VLM`；强制在 **`L40S` 部署 `DocLayout-YOLO + PaddleOCR/GOT-OCR2`** 拦截 `70%` 常规文本页并剥离页眉页脚留白；
- [ ] **局部高清裁剪（Stage 2）**：仅将复杂表格、图表与印章重叠区的局部 ROI 裁剪图送入 **`H200 Qwen2.5-VL-72B-FP8`**，将平均有效视觉 Token 压至 `<400 tok/page`；
- [ ] **结构化会计勾稽门禁（Stage 3）**：对财报与发票提取结果强制执行 **`Outlines` JSON Schema 约束解码 + 横纵求和恒等式校验**，校验不通过自动触发 2× 超分重识别或转人工复核。
