# 企业级大小模型级联路由（`RouteLLM / 首词置信度级联`）与蒸馏飞轮（`SLM Distillation Flywheel`）选型及容量精算指南（`#967`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-cascade-routing-slm-distillation-flywheel-967-faq.en.md`)](enterprise-cascade-routing-slm-distillation-flywheel-967-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#582`)**: **[打开大小模型分流比 (72% SLM + 28% LLM) 计算器、RouteLLM vs 首词 Logprob 级联矩阵与数据蒸馏飞轮沙盘](../h5/cascade-routing-slm-distillation-flywheel-967-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-cascade-routing-slm-distillation-flywheel-967-sizer.html](../reports/enterprise-cascade-routing-slm-distillation-flywheel-967-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-cascade-routing-slm-distillation-flywheel-967-cards.html](../reports/enterprise-cascade-routing-slm-distillation-flywheel-967-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [开源模型家族选型 (`#932`)](enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-faq.md) · [GenAI 可观测与 Langfuse 采集 (`#954`)](enterprise-genai-observability-otel-langfuse-finops-954-faq.md)

![Enterprise Cascade Routing & SLM Distillation Flywheel Summary](../../assets/svg/enterprise-cascade-routing-slm-distillation-flywheel-967-faq-summary.svg)

---

## 📌 一、一页纸核心结论速览（Executive Summary）

对任何企业 AI 中台的线上真实流量做复盘都会发现一条铁律：**`70%~75%` 的日常请求属于模式固定的“常规任务”（意图分类、会议纪要总结、中英互译、固定字段 JSON 抽取、标准 FAQ 问答），只有 `25%~30%` 的请求真正需要 `235B/671B` 旗舰大模型的跨步逻辑推理能力！**
- 如果把 `100%` 的流量无脑全打给 `DeepSeek-V3/R1 671B` 或 `Qwen3-235B`，企业需要采购 **`64× H200 ($4.61M)`**，且简单分类任务的 `TTFT` 也被拖慢到 `380 ms`；
- 反之，如果只用简单的关键词或未微调的通用 `8B` 小模型硬抗，遇到隐蔽的复杂逻辑题时小模型胡编乱造，整体业务准确率会暴跌 `9.5 pts`！

**三大黄金选型与定容铁律（保持旗舰模型 `98.8%` 的端到端质量得分，将集群从 `64× H200` 压至 `20× H200`，3 年净省 `$3.17M / -68.8%`）**：
1. **双保险级联路由（`3.5 ms 语义难度分类器 + 首 3-Token 对数概率差值自检 Logprob Margin Cascade`）**：
   - **第一级（网关侧 `3.5 ms` `RouteLLM / DeBERTa` 难度评分）**：识别出显式复杂推理题（约 `20%`）直接路由给 `16× H200` 上的 `235B/671B` 旗舰池；其余 `80%` 请求进入 `4× H200` 上的 **`Qwen3-8B/14B FP8` 垂域小模型池**；
   - **第二级（小模型首 3 个词 `Top-1 - Top-2 Logprob Margin` 实时置信度兜底）**：如果小模型在吐前 3 个词时出现犹豫（对数概率差值 $\Delta \log P < \tau$，占总流量的 `8%`），**在 `18 ms` 内立即中断小模型并无缝升级（Escalate）转发给旗舰大模型池**——最终实现 **`72%` 流量由小模型闭环、`28%` 流量由大模型兜底**，综合准确率达旗舰全量的 **`98.8%`**！
2. **构建“线上大模型日志自动蒸馏小模型”的数据飞轮（`Automated Teacher-to-Student Distillation Flywheel`）**：
   - 每周从 `Langfuse v3 (ClickHouse)` 中自动捞取被升级到 `235B/671B` 旗舰模型的困难样本与高分回答，在夜间利用闲置卡跑 `SFT + DPO` 蒸馏进 `8B/14B` 学生模型——让小模型能接住的流量比例在 4 周内从首日的 `45%` 稳步爬升至 **`72%+`**！

| 评估指标（`400 QPS` 企业综合 AI 中台 · 质量红线 `≥98.5%` 旗舰分） | ⛔ 全量请求直打 `235B/671B` 旗舰大模型池 | ⚠️ 静态意图路由 + 未蒸馏原生 `8B` 小模型 | ✅ `难度分类 + Logprob 级联路由` + 每周在线蒸馏 `8B/14B` (`4+16=20×H200`) | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **小模型成功分流卸载率 (`SLM Offload Ratio`)** | `0.0%`（大炮打蚊子） | `65.0%`（但误判复杂题无法自救） | **`72.0%`（`80%` 初筛进入小模型，其中 `8%` 低置信度自动升级大模型）** | **砍掉大模型 `72%` 请求压力** |
| **端到端业务评测集相对旗舰质量得分** | `100.0%`（基准线） | `90.5%`（不达标，复杂题幻觉严重） | **`98.8%`（`Logprob` 置信度拦截 + 垂域蒸馏抹平差距）** | **业务方无感知平滑降本** |
| **全平台加权平均首字延迟 (`Avg P95 TTFT`)** | `380 ms` | `145 ms` | **`132 ms`（快 `2.88×`，72% 常规请求在 `75 ms` 内极速返回！）** | **大幅改善前端交互响应** |
| **所需 GPU 总规模与 3 年总 TCO** | `64× H200`（**`$4.61M`**） | `24× H200`（`$1.73M`） | **`4× H200 (SLM) + 16× H200 (LLM) = 20× H200`（`$1.44M`）** | **3 年净省 `$3.17M (-68.8%)`** |

---

## 🏗️ 二、`RouteLLM` 难度初筛 + `Logprob Margin` 置信度级联与每周蒸馏飞轮参考架构（Reference Architecture）

```mermaid
flowchart TB
    Req["企业全量 400 QPS 请求"] --> R1["1. 网关难度分类器 (3.5ms RouteLLM / DeBERTa)<br/>预测问题复杂度得分 s ∈ [0, 1]"]

    R1 -->|"s ≥ 0.75 (20% 显式复杂题)"| Big["3. 旗舰教师模型池 (16× H200 · 235B/671B)<br/>攻克复杂多步推理与疑难长尾 (合计承接 28% 流量)"]

    R1 -->|"s &lt; 0.75 (80% 常规/中等题)"| Small["2. 垂域蒸馏学生池 (4× H200 · Qwen3-8B/14B FP8)<br/>极速生成 (TTFT 75ms) 并实时监测前 3 词 Logprob Margin Δ"]

    Small -->|"Δ &lt; τ (8% 犹豫不自信)<br/>18ms 瞬时升级兜底!"| Big
    Small -->|"Δ ≥ τ (72% 高置信度直接返回)"| Out["客户端极速响应 (平均 TTFT 132ms · 质量 98.8%)"]

    Big -.->|"4. 每周在线蒸馏飞轮 (Langfuse ClickHouse)<br/>收集那 8% 被升级的黄金样本 ➔ 夜间 Kueue 借卡蒸馏更新 8B/14B"| Small
```

---

## ✅ 三、上线前核对清单（Pre-Production Checklist）

- [ ] **绝不上线“只有前置分类器、没有模型自检升级通道”的单向死路由**——必须在小模型推理引擎侧采集前 `3~5` 个输出 Token 的 `logprobs`，当 `exp(logprob_1) - exp(logprob_2) < 0.35` 时自动触发向旗舰大模型透明重试；
- [ ] **把“被升级（Escalated）的请求日志”作为最高价值的训练资产**：因为这些正是当前 `8B/14B` 小模型还不会、但业务真实高频遇到的盲区，每周自动清洗后用 `LoRA / 全参 SFT` 喂给小模型，形成越用越省卡的正向飞轮。
