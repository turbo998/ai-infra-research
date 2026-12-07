# 企业级批量异步推理（Batch Inference）、海量数据清洗与离线合成数据管线选型指南：Azure OpenAI Global Batch / Bedrock Batch (50% 折扣) vs. 自建字典序前缀排序 + 夜间潮汐批处理池容量与 TCO 精算

> **导读 / 适用读者**：本文面向规划**全量客服录音每日离线质检、亿级商品详情多语种翻译、CRM 历史工单标签打标以及大模型微调合成数据（Synthetic Data Generation）管线**的 **Cloud & AI Solution Architect**。全文严格从**把离线批处理直接塞进在线实时 API 或无序 FIFO 批处理反模式 vs. 公有云 `50%` 折扣异步批处理 API（`Azure OpenAI Global Batch` / `AWS Bedrock Batch Inference`）vs. 自建 `Spark/DuckDB 字典序前缀重排 (Lexicographic Prefix Sort) + SGLang RadixAttention (命中率 94.5%) + 夜间潮汐借卡高吞吐池`**出发，彻底讲透：**为什么日均处理 `150 亿`（`15B`）Tokens 的离线任务若按原始乱序 JSONL 提交，会导致 HBM Prefix Cache 反复颠簸（命中率跌至 `18.0%`）并烧掉 `64× H200`（`$4.61M`）？如何通过“提交前按 `(系统提示词模版ID, 共享长文档ID)` 字典序排序（Prefix 命中率飙升至 `94.5%`）+ 放宽单字 TPOT 跑大 Batch（`B=256+`）+ 夜间 `21:30–08:30` 免费借用日间在线池闲置卡消化 `75%` 任务量”，将专用批处理硬件从 `64× H200`（`$4.61M`）压降至 `16× H200`（`$1.15M`，立省 `$3.46M / -75.0%`）？**
> - **英文伴侣版本 (English Companion)**：[Enterprise Batch Inference & Offline Data Pipeline Selection: Cloud Batch API (50% Off) vs. Radix-Sorted + Nighttime Tidal Batch Sizer](./enterprise-batch-inference-cloud-batch-api-vs-radix-sorted-offpeak-sizer-faq.en.md)
> - **交互式 H5 学习页 (`#483`)**：[batch-inference-cloud-batch-vs-radix-sorted-offpeak-lab.html](../h5/batch-inference-cloud-batch-vs-radix-sorted-offpeak-lab.html)
> - **独立 HTML 计算器**：[enterprise-batch-inference-cloud-batch-api-vs-radix-sorted-offpeak-sizer.html](../reports/enterprise-batch-inference-cloud-batch-api-vs-radix-sorted-offpeak-sizer.html)
> - **7-Card 4:5 视觉报告**：[enterprise-batch-inference-cloud-batch-api-vs-radix-sorted-offpeak-sizer-cards.html](../reports/enterprise-batch-inference-cloud-batch-api-vs-radix-sorted-offpeak-sizer-cards.html)

![Enterprise Batch Inference Architecture Summary](../../assets/svg/enterprise-batch-inference-cloud-batch-api-vs-radix-sorted-offpeak-sizer-faq-summary.svg)

---

## 一、Executive Summary：3 分钟看懂核心结论

| 核心决策指标（日均 `150亿` / `15B` 离线处理 Tokens · `24小时` 交付 SLA · `70B FP8`） | ⛔ 反模式：原始乱序 FIFO 提交 + 独占批处理集群（或混入在线 API） | ☁️ 方案 A：`Azure OpenAI Global Batch / AWS Bedrock Batch`（官方 `50%` 折扣） | ✅ 方案 B（推荐 ≥`50亿` Tokens/天）：`字典序前缀重排 + SGLang Radix + 夜间潮汐借卡` | 架构收益 / 选型依据 |
| :--- | :--- | :--- | :--- | :--- |
| **共享文档与 Few-Shot Prefix 缓存命中率** | `18.0%`（乱序执行导致不同文档/模版互相驱逐 HBM KV） | 云端透明处理 | **`94.5%`（提交前用 DuckDB 按 `(Template_ID, Doc_ID)` 字典序聚簇排序！）** | **Prefill 算力削减 `-93.3%`** |
| **对日间在线交互业务的 SLA 干扰** | ⛔ 若混跑在线接口导致 `P99 TTFT` 暴涨 `4.8×` | `0.0%`（独立配额池） | **`0.0%`（`75%` 任务在 `21:30–08:30` 夜间低谷借卡跑完，日间仅跑 `16` 张专属卡）** | **零干扰消化百亿级离线流量** |
| **单卡有效吞吐（放宽 TPOT 至 `80ms`）** | `~1,850 tok/s/GPU` | N/A | **`~7,400 tok/s/GPU`（`B=256+` 大 Batch 跑满 Tensor Core MFU + `94.5%` KV 命中）** | **单卡有效产出翻 `4.0×`** |
| **专用批处理 GPU 规模与 3 年 TCO** | `64× H200`（**`$4.61M`**） | 约 `$2.45M`（`<20亿` Tokens/天或季度洪峰首选） | **`16× H200` 专属卡 + `$0` 夜间借用 `48× H200` = `16× H200`（`$1.15M`）** | **立省 `$3.46M`（`-75.0%`）** |

---

## 二、为什么离线批处理提交给 `vLLM / SGLang` 前，只加一行 `ORDER BY` 就能让吞吐翻 4 倍？

```mermaid
flowchart LR
    subgraph Bad["⛔ 反模式：按业务库主键乱序提交 JSONL 批处理 (64× H200 = $4.61M)"]
        B1["10,000 份合同 × 每份提 50 个问题<br/>按工单时间乱序排列提交"] --> B2["HBM 容量有限，合同 #1 的 KV 刚算完<br/>就被合同 #2..#500 冲掉"]
        B2 --> B3["Prefix 命中率仅 18% · 重复计算 50 次<br/>白白烧掉 64× H200 ($4.61M)"]
    end
    subgraph Good["✅ 生产范式：DuckDB 字典序前缀排序 + 夜间潮汐借卡 (16× H200 = $1.15M)"]
        G1["Step 1: 提交前在 DuckDB/Spark 执行<br/>ORDER BY system_prompt_id, doc_hash"] --> G2["Step 2: 同一合同的 50 个问题连续进入 SGLang<br/>第 1 问算完 KV，后 49 问 100% 命中 HBM!"]
        G2 --> G3["Step 3: 夜间借用 48 张闲置推理 H200 开 B=256<br/>专用批处理卡从 64 缩至 16 张 (省 $3.46M)"]
    end
```

---

## 三、生产落地 Checklist

- [ ] **严禁离线 ETL 调用实时在线 `/chat/completions` 接口**：所有容忍延迟 `>5 分钟` 的数据清洗、打标、翻译、摘要任务，必须走异步队列（公有云走 **`50%` 折扣的 Global Batch API**，自建走独立 Kafka/S3 JSONL 批处理管道）；
- [ ] **提交前强制字典序排序（Lexicographic Prefix Sorting）**：在读取 Parquet/JSONL 喂给 `SGLang / vLLM` 之前，强制按 `ORDER BY substr(prompt, 1, 512)` 或 `(template_id, document_id)` 排序，将 Prefix Cache 命中率锁死在 **`>90%`**；
- [ ] **专用批处理引擎参数调优**：将离线推理引擎的 `--max-num-seqs` 调大至 `256–512`（关闭低延迟限制，允许 TPOT 放宽至 `60–100ms`），最大化 GPU 算力利用率（MFU）。
