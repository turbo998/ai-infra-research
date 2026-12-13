# 企业级高吞吐离线批处理与数据合成工厂（`Batch API` vs. `Ray Data + 全局前缀重排`）选型及零成本夜间借卡精算指南（`#962`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-offline-batch-prefix-sorting-factory-962-faq.en.md`)](enterprise-offline-batch-prefix-sorting-factory-962-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#577`)**: **[打开全局字典序前缀重排 (14%➔86% 命中率, 3.4× 吞吐) 计算器、云端 5 折 Batch API vs 自建夜间借卡选型沙盘](../h5/offline-batch-prefix-sorting-factory-962-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-offline-batch-prefix-sorting-factory-962-sizer.html](../reports/enterprise-offline-batch-prefix-sorting-factory-962-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-offline-batch-prefix-sorting-factory-962-cards.html](../reports/enterprise-offline-batch-prefix-sorting-factory-962-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [前缀缓存与四段式 Prompt (`#942`)](enterprise-prefix-caching-radix-cacheblend-template-942-faq.md) · [K8s Kueue 昼夜潮汐借卡 (`#951`)](enterprise-k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-faq.md)

![Enterprise Offline Batch & Global Prefix Sorting Summary](../../assets/svg/enterprise-offline-batch-prefix-sorting-factory-962-faq-summary.svg)

---

## 📌 一、一页纸核心结论速览（Executive Summary）

企业除了白天的实时对话，每天还有海量的 **T+1 离线批处理与合成数据任务**（如：全量客服通话质检打标、百万份财报/合同字段抽取、全商品库多语言翻译、以及用 `DeepSeek-R1` 蒸馏小模型的合成思维链数据工厂，月处理量高达 **`5 亿条 / 2.5 万亿 Token`**）。

纯业务研发团队常犯两个价值百万美元的错误：
1. **“按数据库自然主键/时间顺序乱序喂给推理引擎”导致前缀缓存命中率仅 `14%`（吞吐暴跌 `70%`）**：
   - 离线表里第 1 行是审合同 A、第 2 行是分类工单 B、第 3 行是抽财报 C……长文档和复杂 Few-Shot 模板交替冲刷 GPU 显存，刚算好的 KV Cache 还没复用就被下一行挤出 HBM（Cache Thrashing），导致 `48× H200` 跑一整天都跑不完！
2. **为离线批处理单独采购一套 `48× H200 ($3.46M)` 专属集群，却放任在线推理集群每晚 `22:00–07:00` 闲置 80% 算力**！

**三大黄金吞吐倍增与零 CapEx 铁律（将离线吞吐提升 `3.4×`，砍掉全部 `48` 张专属批处理卡，3 年净省 `$3.46M / -100%`）**：
1. **推理前强制加一行 `ORDER BY (system_prompt_id, document_id)`（全局字典序前缀重排，`Global Lexicographical Prefix Sorting`）**：
   - 在 `Spark / Ray Data / DuckDB` 读取离线 Parquet 分区时，**先按共享前缀文本的字典序（或模板+长文档哈希）做一次全局排序再按块流式送入同一个 `SGLang / vLLM` 实例**；
   - 针对同一份 32K 财报或同一套 Few-Shot 模板的 500 个问题会紧挨着在同一秒进入同一台机器，**只在第 1 条算 1 次 Prefill，后 499 条 100% 命中 HBM 显存前缀缓存**！全批处理缓存命中率从 `14%` 飙升至 **`86%`**，单卡有效吞吐从 `2,850 tok/s` 暴涨 **`3.4 倍` 至 `9,690 tok/s`**！
2. **解除在线 SLA 紧箍咒：切入“离线吞吐狂暴模式（`max_num_batched_tokens = 16384`，Batch Size 拉满至显存水位 `92%`）”**：
   - 离线批处理不需要保 `< 200 ms TTFT` 或 `< 25 ms TPOT`！将 `max_num_seqs` 拉大到 `256~512`，彻底吃满 GPU Tensor Core 与 HBM 带宽！
3. **通过 `K8s Kueue` 在夜间 `22:00–07:00` 借用 `32` 张闲置在线推理卡（`6.5 小时` 跑完原需 48 卡跑 15 小时的全天批处理，`0` 新增买卡成本！）**。

| 评估指标（每日 `1,600 万条` / 月 `2.5T Tokens` 离线抽取与数据合成） | ⛔ 数据库乱序直推 + 独立采购 `48× H200` 批处理集群 | ⚠️ 云端托管 `Batch API`（享按量 `5 折`，24h 异步交付） | ✅ `Ray Data 全局前缀重排` + 离线大 Batch + 夜间借用 `32` 张在线卡 | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **批次内 Prefix Cache 命中率 (`Cache Hit Rate`)** | `14.0%`（不同模板/文档随机穿插，频繁互踢 KV） | 云端内部黑盒调度 | **`86.0%`（`ORDER BY` 字典序聚簇，同文档/同模板连续命中）** | **白捡 `72 pts` 缓存命中率** |
| **单张 H200 等效有效处理吞吐 (`Effective tok/s/GPU`)** | `2,850 tok/s` | 云端托管配额 | **`9,690 tok/s`（提升 `3.40×`！）** | **总计算时长缩短 `-70.6%`** |
| **每日全量批处理完成耗时 (`Wall-Clock Time`)** | `14.8 小时`（48 卡乱序慢算） | `6~24 小时`（不保固定时刻完成） | **`6.5 小时`（借用 `32` 张夜间闲置在线卡，在早高峰 `07:00` 前准时收工！）** | **完美塞进 `9h` 夜间潮汐窗口** |
| **所需新增专属 GPU 与 3 年总 TCO** | `48× H200`（**`$3.46M`**） | `$2.16M`（5 折 API 账单） | **`0 张新增专属卡`（复用在线池夜间闲置算力，边际电费仅 `$0.12M`）** | **3 年净省 `$3.34M~$3.46M (-96.5%)`** |

---

## 🏗️ 二、`Ray Data` 全局字典序前缀重排 + `Kueue` 夜间潮汐借卡参考架构（Reference Architecture）

```mermaid
flowchart LR
    Lake["企业数据湖 (OneLake / S3 Parquet)<br/>每日 1,600 万条待处理工单/财报/合成种子"] --> Sort["1. Ray Data / Spark 预处理重排层 (CPU)<br/>核心魔法: ORDER BY (prompt_template_id, doc_hash, question_id)<br/>将共享同一长文档/Few-Shot 的数千条请求聚簇在一起!"]

    Sort -->|"按前缀分桶路由"| Night["2. 夜间借用的在线推理池 (22:00–07:00 · 32× H200)<br/>① K8s Kueue 自动将在线闲置卡切入离线高吞吐配置<br/>② max_num_batched_tokens=16384 · 显存水位压满 92%<br/>③ 前缀命中率 14% ➔ 86% · 单卡吞吐飙升 3.4×!"]

    Night -->|"Checkpoint 逐块落盘"| Out["3. 06:30 AM 准时写回数据湖结果表<br/>07:00 AM 归还全部 32 张 H200 迎接早高峰在线流量"]
```

---

## ✅ 三、上线前核对清单（Pre-Production Checklist）

- [ ] **凡是离线批处理作业，在调用大模型前必须先对输入表执行 `ORDER BY Shared_Prefix`（按共享长上下文/模板字典序重排）**——这是不改一行模型代码就能让离线吞吐翻 **`3~4 倍`** 的最高性价比架构动作；
- [ ] **若企业尚未自建 GPU 集群（纯 API 用户），所有非实时任务一律改走云厂商 `Batch API`（Azure OpenAI / Anthropic / DeepSeek 均提供 `50%` 价格折扣且不挤占在线 `TPM/PTU` 配额）**；
- [ ] **离线作业必须实现“分片幂等断点续跑（`Chunked Idempotent Checkpointing`）”**——每算完 `10,000` 条立即提交 Parquet 分区，即使清晨 `07:00` 被在线流量抢占驱逐，当晚 `22:00` 也能从断点毫秒级接续。
