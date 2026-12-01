# 企业电商搜索、千人千面推荐与对话式导购助手选型（`Vertex AI Search for Commerce` vs `AWS Personalize + Bedrock` vs `Azure AI Search` vs `四级漏斗 Milvus + 8×L40S 精排 + 16×H200 导购 Agent`）精算指南

> **关联导航**：[English Version](./enterprise-ecommerce-search-recsys-shopping-agent-vertex-aws-sizer-faq.en.md) · [H5 交互精学页](../h5/ecommerce-search-recsys-shopping-agent-vertex-aws-sizer-lab.html) · [HTML 交互容量计算器](../reports/enterprise-ecommerce-search-recsys-shopping-agent-vertex-aws-sizer.html) · [7-Card 4:5 测评报告](../reports/enterprise-ecommerce-search-recsys-shopping-agent-vertex-aws-sizer-cards.html) · [可复现实验](../../experiments/enterprise_ecommerce_search_recsys_shopping_agent_vertex_aws_sizer/run.py)

![Enterprise E-Commerce Search & Shopping Agent Selection Summary](../../assets/svg/enterprise-ecommerce-search-recsys-shopping-agent-vertex-aws-sizer-faq-summary.svg)

---

## 一、 核心结论卡片（3 分钟速读）

| 评估维度 | Google Vertex AI Search for Commerce + Gemini | AWS Personalize + Bedrock Rufus-Style | Azure AI Search (Semantic) + PTU | **混合四级漏斗（Milvus/Vespa + `8×L40S` 精排 + Redis 锁价 + `16×H200` 导购）** |
| :--- | :--- | :--- | :--- | :--- |
| **3 年总 TCO（`1,000 万 SKU` · `2,000 QPS` 搜推 + `150 QPS` 导购）** | `$6.48M` | `$5.84M` | `$4.92M` | **`$1.85M`（节省 `$4.63M` / `-71.5%`）** |
| **主搜与推荐信息流延迟（`P99`）** | `48.0 ms` | `54.0 ms` | `44.0 ms` | **`24.5 ms`（BM25+双塔 `8ms` + L40S 精排 `11ms`）** |
| **对话式 AI 导购首字响应（`P99 TTFT`）** | `620.0 ms` | `590.0 ms` | `480.0 ms` | **`285.0 ms`（仅注入 Top-8 实时结构化商品卡）** |
| **加购与下单转化率提升（`CVR Lift`）** | `+12.4%` | `+11.2%` | `+13.8%` | **`+18.4%`（意图拆解 + 实时库存/尺码过滤）** |
| **价格/大促券后价/库存幻觉率** | `1.8%` | `2.1%` | `1.2%` | **`0.0%`（Redis `0.5s` CDC 占位符服务端强替换）** |
| **商品上下架与秒杀库存同步延迟** | `30.0 s` | `45.0 s` | `15.0 s` | **`0.5 s`（向量库不存动态价格，Redis 实时拼接）** |

**一句话架构师裁决**：
在千万级 SKU、峰值 `2,000 QPS` 的零售与电商平台中，**绝对禁止让大模型直接参与商品初筛，也绝对禁止把动态价格与实时库存写进向量数据库 Embedding**（会导致秒杀超卖与价格幻觉客诉）。最佳生产架构是 **“搜推与导购解耦的四级实时漏斗”**：
1. **Stage 1（`8.0 ms`）**：`Milvus / Vespa` 混合词法 `BM25`（锁死型号/品牌精确匹配）+ 双塔 `Int8 HNSW` 向量召回，从 `1,000 万 SKU` 粗排 `500` 个候选；
2. **Stage 2（`11.0 ms`）**：`8× L40S`（`TensorRT-FP8`）拼接用户实时点击序列特征，执行 `Cross-Encoder + GBDT` 转化率（`pCVR`）精排，浓缩至 `Top-20`；
3. **Stage 3（`1.5 ms`）**：通过 `Redis Enterprise`（`0.5s` CDC 同步）毫秒级过滤缺货尺码并注入实时券后价；
4. **Stage 4（`285 ms TTFT`）**：仅对触发对话导购的 `150 QPS` 流量，将 `Top-8` 精排商品结构化摘要送入 **`16× H200`（`Qwen2.5-72B-FP8`）** 生成选购对比，且价格字段采用服务端 `{{SKU_PRICE_ID}}` 模板强替换，实现 **`0.0%` 价格幻觉**，3 年净省 **`$4.63M`（`-71.5%`）**。

---

## 二、 灵魂拷问 Q&A（架构师选型避坑）

### Q1：为什么电商搜索不能只用纯向量召回（Pure Vector Search）？
当用户搜索具体零件号或型号（如 `iPhone 16 Pro 256GB 白色` 或工业轴承编号 `SKF-6205-2RS`）时，纯稠密向量会把语义相近但型号不同的 `128GB` 或 `6204` 排在前面。必须采用 **BM25 稀疏精确匹配 + 双塔稠密向量 + RRF（倒数秩融合）**，兼顾长尾口语化意图（“适合露营防雨的轻便帐篷”）与型号零误差。

### Q2：为什么大模型导购经常报出过期促销价或推荐已售罄尺码？如何彻底根治？
向量索引重建通常有 `15–60 秒` 延迟，大促期间商品价格与库存每秒变动数千次。**架构铁律**：向量库与 LLM Prompt 中只传递静态属性与 `SKU_ID`，实时库存过滤在 Stage 3 由 `Redis` 位图在 `1.5 ms` 内完成，前端渲染的金额直接由交易计价引擎通过 `{{PRICE_SKU_1092}}` 占位符注入，LLM 物理上无法篡改任何一分钱价格。

---

## 三、 端到端系统参考架构（Mermaid）

```mermaid
flowchart LR
    A["用户请求 (2,000 QPS 主搜 / 150 QPS 导购)"] --> B["Stage 1: Milvus/Vespa 混合召回 (8.0ms)<br/>BM25 精确型号 + 双塔 Int8 向量 (10M → 500)"]
    B --> C["Stage 2: 8× L40S 实时特征精排 (11.0ms)<br/>TensorRT-FP8 Cross-Encoder + GBDT (500 → 20)"]
    C --> D["Stage 3: Redis 实时库存与锁价 (1.5ms)<br/>0.5s CDC 剔除断码缺货 · 注入券后价占位符"]
    D -- "主搜/推荐流 (24.5ms P99)" --> E["直接返回高转化率商品瀑布流"]
    D -- "对话式导购流 (150 QPS · Top-8 SKU)" --> F["Stage 4: 16× H200 导购 Agent (285ms TTFT)<br/>多维对比 / 穿搭组合 + 服务端价格模板强替换 (0% 幻觉)"]
```

---

## 四、 生产落地 Checklist
- [ ] **动静分离索引**：静态图文属性入向量库，动态价格/库存/促销券入 Redis，严禁因改价触发全量 Embedding 重算。
- [ ] **搜索词意图快慢分流**：短词（`≤3` 个词如“运动鞋”）走 `24.5ms` 传统搜推快车道；长句多约束问答（“预算3000以内适合送父母的静音破壁机对比”）自动唤起 `16× H200` 导购助手。
