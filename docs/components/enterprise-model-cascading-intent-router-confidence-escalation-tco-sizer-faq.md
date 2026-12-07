# 企业级智能客服工单分流、意图路由与级联模型（Model Cascading / RouteLLM）选型指南：全量旗舰大模型通吃 vs. 三阶置信度级联路由容量与 TCO 精算

> **导读 / 适用读者**：本文面向规划**全渠道智能客服、ITSM 运维工单助手、银行理财顾问与电商售后问答平台**的 **Cloud & AI Solution Architect**。全文严格从**全量流量硬塞 `671B` 旗舰推理模型反模式 vs. 云端托管模型路由器（`Azure AI Foundry Model Router` / `AWS Bedrock Intelligent Prompt Routing`）vs. 自建三阶置信度级联路由（`Tier-0: 4×L40S DeBERTa 意图快筛 (45% 流量, 18ms) -> Tier-1: 8×H200 Qwen2.5-32B-FP8 对数概率熵门禁 (40% 流量, 420ms) -> Tier-2: 12×H200 DeepSeek-671B 疑难升级 (15% 流量)`）**出发，彻底讲透：**为什么用 `671B` 旗舰大模型去回答“我的快递到哪了 / 如何重置密码”（占客服流量 `85%`），会导致平均响应高达 `3,850ms` 并烧掉 `96× H200`（`$6.91M`）？如何通过三阶置信度级联与首 8 Token 对数概率信息熵（Logprob Entropy $H(p) < 0.35$）早停升级机制，将平均端到端延迟压至 `580ms`（`-84.9%`）、解决准确率提升至 `95.6%`，并将 3 年 GPU TCO 从 `$6.91M` 压降至 `$1.54M`（立省 `$5.37M / -77.7%`）？**
> - **英文伴侣版本 (English Companion)**：[Enterprise Model Cascading & Intent Routing Selection: Monolithic Flagship vs. 3-Tier Confidence-Calibrated Cascade Sizer](./enterprise-model-cascading-intent-router-confidence-escalation-tco-sizer-faq.en.md)
> - **交互式 H5 学习页 (`#481`)**：[model-cascading-intent-router-confidence-escalation-lab.html](../h5/model-cascading-intent-router-confidence-escalation-lab.html)
> - **独立 HTML 计算器**：[enterprise-model-cascading-intent-router-confidence-escalation-tco-sizer.html](../reports/enterprise-model-cascading-intent-router-confidence-escalation-tco-sizer.html)
> - **7-Card 4:5 视觉报告**：[enterprise-model-cascading-intent-router-confidence-escalation-tco-sizer-cards.html](../reports/enterprise-model-cascading-intent-router-confidence-escalation-tco-sizer-cards.html)

![Enterprise Model Cascading Architecture Summary](../../assets/svg/enterprise-model-cascading-intent-router-confidence-escalation-tco-sizer-faq-summary.svg)

---

## 一、Executive Summary：3 分钟看懂核心结论

| 核心决策指标（`1,200 QPS` 全渠道智能客服与工单中心） | ⛔ 反模式：100% 流量全部送入 `671B` 旗舰大模型 | ☁️ 方案 A：`Azure AI Foundry Model Router / Bedrock Prompt Routing` | ✅ 方案 B（推荐 ≥`200 QPS`）：三阶置信度级联 `4×L40S + 8×H200 (32B) + 12×H200 (671B)` | 架构收益 / 选型依据 |
| :--- | :--- | :--- | :--- | :--- |
| **各层级流量分担比例** | `100%` 跑 `671B` | 自动按 Prompt 复杂度二分类路由 | **`45%` 走 `L40S` 意图/FAQ + `40%` 走 `32B` + 仅 `15%` 走 `671B`** | **砍掉 `85%` 的 671B 算力消耗** |
| **加权平均端到端响应延迟（E2EL）** | `3,850 ms` | `920 ms` | **`580 ms`**（`45%` 请求 `18ms` 秒回，`40%` 请求 `420ms`） | **响应提速 `6.64×`（`-84.9%`）** |
| **工单一次性解决准确率（Resolution F1）** | `94.0%`（大模型在固定流程上偶发自由发挥） | `94.8%` | **`95.6%`**（高频标准流程走受控确定性模板 + 疑难走 `671B`） | **准确率提升 `+1.6 pts`** |
| **所需 GPU 规模（自建集群）** | `96× H200` | 云端托管按 Token 计费 | **`20× H200 (8张32B + 12张671B) + 4× L40S = 24 GPUs`** | **H200 卡数缩减 `-79.2%`** |
| **3 年总拥有成本（TCO）** | **`$6.91M`** | `~$2.85M`（`<150 QPS` 免运维首选） | **`$1.54M`**（`$1.44M H200` + `$0.10M L40S`） | **立省 `$5.37M`（`-77.7%`）** |

---

## 二、为什么不能用“先让小模型完整生成完 500 字、不满意再重跑大模型”的串行 FrugalGPT？

```mermaid
flowchart LR
    subgraph Bad["⛔ 反模式：100% 流量进 671B 或串行生成完整回答再重试 (96× H200 = $6.91M)"]
        B1["45% 查物流/改密码 + 40% 常规问答<br/>全部涌入 671B 旗舰模型"] --> B2["或先让小模型花 800ms 吐完 500 字<br/>发觉不确定再重跑 671B (延迟翻倍!)"]
        B2 --> B3["平均延迟高达 3,850ms<br/>白白烧掉 96× H200 ($6.91M)"]
    end
    subgraph Good["✅ 生产范式：前置 DeBERTa 路由 + 首 8 Token 对数熵早停升级 (24 GPUs = $1.54M)"]
        G1["Tier 0 (4× L40S): DeBERTa 意图分类<br/>18ms 直接解决 45% 查单/标准 FAQ"] --> G2["Tier 1 (8× H200 Qwen-32B-FP8):<br/>处理 40% 常规工单 (420ms)<br/>首 8 Token 熵 H(p)>0.35 则 45ms 早停升级"]
        G2 --> G3["Tier 2 (12× H200 DeepSeek-671B):<br/>仅承接 15% 跨条款争议与疑难推理<br/>总卡数 96 → 24 GPUs · 立省 $5.37M"]
    end
```

### 灵魂拷问 1：如何在不增加长尾延迟的前提下，精准判断一个问题是该留给 `32B` 还是升级给 `671B`？
- **两级零浪费路由机制（前置分类器 + 首 8 Token 对数概率熵早停）**：
  1. **生成前前置分流（Pre-Generation Router，`8ms`）**：在 `4× L40S` 上部署微调过的 `DeBERTa-v3 / RouteLLM` 分类器，直接将 `45%` 明确意图（查账单、退换货标准 API）在 Tier 0 闭环，并将明确的多跳推理/投诉直接路由给 Tier 2（`671B`）；
  2. **生成中首 8 Token 对数概率熵早停（First-8-Token Logprob Entropy Gate，`45ms`）**：对进入 Tier 1（`32B`）的请求，网关实时监控前 8 个输出 Token 的条件概率熵 $H(p) = -\sum p_i \log p_i$。若发现 `32B` 模型在开头几个词就犹豫不决（$H(p) \ge 0.35$），**无需等它吐完 500 个字，在第 `45ms` 立即中断 Tier 1 并无缝切换至 Tier 2（`671B`）**！

---

## 三、生产落地 Checklist

- [ ] **Tier 0 确定性意图剥离（`4× L40S`）**：将查单、重置密码、固定资费查询等 `40%–50%` 流量交由 `DeBERTa-v3 + 认证 FAQ 模板/API` 处理（`18ms`），严禁消耗大模型算力；
- [ ] **Tier 1 / Tier 2 双池配比（`8× H200 32B + 12× H200 671B`）**：通过 `logprobs` 置信度门禁控制升级率在 `15%` 左右；
- [ ] **闭环蒸馏飞轮**：每周自动收集被升级到 `671B` 的真实高难样本，蒸馏微调至 `32B` 模型（结合 `#862` S-LoRA），持续压降 Tier 2 升级比例。
