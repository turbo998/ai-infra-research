# 企业级大模型全栈可观测性（`OpenTelemetry GenAI + DCGM`）、Token FinOps 内部核算分摊与夜间潮汐 `LLM-as-a-Judge` 算卡指南（#814）

> **Language / 语言**: **简体中文** | [English](./enterprise-genai-observability-otel-dcgm-token-finops-chargeback-sizer-faq.en.md) · [📱 打开交互式 H5 精读与 Token FinOps 算卡沙盘](../h5/genai-observability-otel-dcgm-token-finops-chargeback-lab.html) · [🧮 打开独立交互计算器 (Sizer)](../reports/enterprise-genai-observability-otel-dcgm-token-finops-chargeback-sizer.html) · [🃏 查看 7-Card 4:5 评测报告](../reports/enterprise-genai-observability-otel-dcgm-token-finops-chargeback-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_genai_observability_otel_dcgm_token_finops_chargeback_sizer/README.md) · [返回总目录](../full-catalog-zh.md)

![企业级大模型全栈可观测性 OpenTelemetry GenAI + DCGM 与 Token FinOps 内部核算及夜间 LLM-as-a-Judge 算卡总览](../../assets/svg/enterprise-genai-observability-otel-dcgm-token-finops-chargeback-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速览）

| 评估维度 | 方案 A：粗放大锅饭共享池 (`No Chargeback` · 无部门配额与死循环熔断，导致 `31.5%` 算力被无效消耗) | 方案 B：全量 Prompt 明文直写商业 SaaS APM + 白天 `100%` 同步 `70B LLM-as-a-Judge` 评测 | 方案 C：仅采集主机 Prometheus 基础指标（无 Token 级 `OTel` 追踪与质量评分） | 方案 D：**`OTel GenAI + ClickHouse` 自适应采样 + 加权 Token FinOps 实时熔断 + 夜间潮汐 `8.2%` 分层 `LLM-as-a-Judge`** ✅ |
|---|---|---|---|---|
| **目标集团平台规模（可调基准）** | **`304× H200` 共享推理平台（`2,000 QPS`，月产 `600 亿 (60B)` Tokens，服务集团 `45` 个业务部门）** | 同左（每条请求产生 `35 KB` 含长 Prompt 的 JSON Span，每天产生 `6.0 TB` 日志直传商业 APM） | 同左（知道 GPU 忙，但完全不知道哪个部门、哪个 Agent 在死循环空烧 Token） | 同左（`100%` 采集全量结构化 Token/延迟/缓存指标 + 仅对异常/慢请求与 `5%` 样本落盘完整 Prompt 正文至列存 `ClickHouse`） |
| **可观测性存储与商业 APM 3 年账单** | `$18.0万`（仅基础日志） | **`$195.0万` ❌**（`6.0 TB/天` 高基数日志写入商业 APM 产生天价摄入与留存费！） | `$24.0万` | **仅 `$23.0万` ✅（`ClickHouse` Zstd `12×` 列式压缩 + 头尾自适应采样，比商业 APM 省 `$172.0万 / -88.2%`！）** |
| **线上质量评测 (`LLM-as-a-Judge`) 占卡成本** | `$0`（无线上质量监控，幻觉率失控） | **`30× H200`（`$236.3万` ❌ · 在白天高峰期拿 `70B` 对 `100%` 流量做同步打分）** | `$0`（盲飞） | **`$0` 新增买卡 ✅（仅抽取 `5%` 分层样本 + `100%` 点踩/低置信样本 = `8.2%` 流量，异步投递至 `#793` 夜间 `21:00–07:00` 空闲推理卡免费评测，立省 `$236.3万`！）** |
| **各部门无效 Token 浪费率（死循环/未命中缓存）** | **`31.5%` 算力浪费 ❌**（相当于 **`96× H200` = `$756.0万`** 被业务部门无限递归 Agent 与未对齐前缀白白烧掉！） | `18.0%` 浪费（有账单但无实时加权配额熔断） | `28.0%` 浪费 | **压降至 `3.2%` ✅（实时按加权成本扣减部门配额 + 拦截 `>15` 步失控 Agent，直接省回 `86× H200` = `$677.3万` 算力！）** |
| **平台真实有效业务支撑能力** | 被迫采购 `304× H200` | 需 `304 + 30 = 334× H200` | `296× H200` | **仅需 `218× H200` 即可支撑同等真实业务量（少买 `86–116` 张 H200！）** |
| **3 年可观测性+评测+浪费算力全口径总账** | **`$774.0万` 隐性损耗** | **`$864.8万`**（含 APM + 评测卡 + 剩余浪费） | **`$685.5万`** | **`$98.6万` ✅（`$23.0万` ClickHouse + `$75.6万` 极小残余损耗 · 比方案 B 净省 `$766.2万 / -88.6%`！）** |

---

## 2. 灵魂拷问 Q&A：为什么集团建好共享 GPU 平台后，各部门“免费敞开用”在 3 个月内就把 300 张 H200 烧光，而上商业 APM 抓内鬼自己又先交了 195 万日志费？（Real-World Pain Points）

### Q1：什么是多租户 AI 平台的“公地悲剧（31.5% Shadow Token Waste）”，如何设计一套让业务部门心服口服的 **加权 Token FinOps 内部核算分摊公式**？
1. **公地悲剧的三大典型罪状**：
   - 当集团 AI 平台不对部门做实时成本分摊（Chargeback / Showback）时，业务研发团队会写出三类灾难性代码：
     1. **失控 Agent 死循环**：工具报错时无限重试 `50` 轮，单次请求吞掉 `80万` Tokens；
     2. **破坏前缀缓存（Prefix Cache Busting）**：把动态时间戳 `current_time = "2026-12-07 10:01:23.456"` 写在 `32K` 系统提示词的**最开头第 1 行**，导致原本 `85%` 命中的 Prefix Cache 瞬间降为 **`0%`**，迫使后端 Prefill GPU 多算 `6×`！
     3. **小任务乱调旗舰慢思考模型**：用 `671B R1` 做简单的正负向情感分类。
2. **让架构与财务完美对齐的“四因子加权 Token 内部结算公式（Weighted Token Chargeback Formula）”**：
   - 绝对不能按“原始输入+输出 Token 总数”一刀切记账（否则没人愿意优化 Prefix Cache）！标准内部核算公式必须按物理 GPU 消耗定价：
     $$\text{Billable\_Units} = w_{\text{miss}} \cdot T_{\text{in, uncached}} + w_{\text{hit}} \cdot T_{\text{in, cached}} + w_{\text{out}} \cdot \left(T_{\text{think}} + T_{\text{answer}}\right)$$
     其中：
     - **未命中缓存输入权重 $w_{\text{miss}} = 1.0$**；
     - **命中 Prefix Cache 输入权重 $w_{\text{hit}} = 0.20$（直接给部门打 2 折！激励业务把静态知识库放前面、动态变量放末尾）**；
     - **Decode 输出与思考词权重 $w_{\text{out}} = 4.0$（反映 Decode 占用 HBM 带宽时长是 Prefill 的 4 倍）**；
   - **网关实时配额与单请求熔断器（Circuit Breaker）**：一旦某条 Agent 会话累计消耗超过 `15` 步或折算成本 `> $0.45`，网关立即触发熔断并告警——上线首月即可砍掉 **`31.5% ➔ 3.2%` 的无效算力浪费（直接省回 `86× H200` = `$677.3万`）**！

### Q2：为什么不能把每天 `1.72 亿` 条请求的完整 Prompt/Response 全扔进商业 APM，也不能在白天同步跑 `100%` 的 `LLM-as-a-Judge`？
1. **日志风暴的破局之道（`100% Metrics + 头尾自适应 Trace 采样 + ClickHouse 列存`）**：
   - 在 `2,000 QPS` 下，若每条请求都记录 `35 KB` 的完整 Prompt、RAG 上下文和思维链，每天会产生 **`6.0 TB`（3 年 `6.57 PB`）** 文本日志，商业 SaaS APM 按 GB 摄入计费 3 年高达 **`$195.0万`**；
   - **双轨方案**：
     - **轨 ①（100% 轻量指标全量入库）**：每条请求仅提取 `240 字节` 的 `OpenTelemetry GenAI` 标准数值属性（`tenant_id`, `model`, `input_tokens`, `cached_tokens`, `thinking_tokens`, `ttft_ms`, `tpot_ms`, `cache_hit_ratio`, `status_code`），100% 写入时序库用于精确到分的 FinOps 账单与 SLA 大盘；
     - **轨 ②（Tail-Based 尾部异常 100% + 正常 5% 载荷入 ClickHouse）**：当且仅当请求发生 **报错、`TTFT > P95`、用户点踩、或命中 `5%` 随机抽样** 时，才将完整 Prompt/Response 正文写入自建 **`ClickHouse`（开启 `ZSTD(3)` 列存压缩，压缩比高达 `12.4×`）**，3 年存储+计算总成本仅 **`$23.0万`（省 `-88.2%`）**！
2. **线上质量评测的破局之道（`8.2%` 高价值样本 + 夜间潮汐零成本 `LLM-as-a-Judge`）**：
   - 将抽样落盘的 `5%` 常规对话 + `100%` 低对数概率（Low-Logprob）/ 用户点踩对话（合计占总流量 **`8.2%`**）写入 Kafka 异步队列，在 **夜间 `21:00–07:00` 借用 `#793` 空闲下来的在线推理 H200** 批量运行 `70B Judge`（评估忠实度 Faithfulness、相关性与工具准确性），**白天占用 `0` 张生产 GPU，省下 `30× H200`（`$236.3万`）**！

---

## 3. 企业级全栈可观测性（`OTel GenAI + DCGM`）与闭环 Token FinOps 参考架构图

```mermaid
flowchart TD
    subgraph Sources["1. 全栈三层遥测信号源 (2,000 QPS · 45 个业务部门)"]
        S1["L7 网关与应用层 (Envoy AI Gateway):<br/>tenant_id, app_id, step_seq, cost_usd, prompt_hash"]
        S2["L5 推理引擎层 (vLLM / SGLang OTel GenAI Spans):<br/>input_tokens, cached_tokens, thinking_tokens, ttft_ms, tpot_ms, kv_usage_pct"]
        S3["L1 硬件与网络层 (NVIDIA DCGM + eBPF):<br/>gpu_temp, power_w, sm_occupancy, pcie_tx, roce_pfc_pause, xid_errors"]
    end

    subgraph Collector["2. OpenTelemetry Collector 双轨分流与实时 FinOps 熔断器"]
        C1["轨 A (100% 零丢失结构化指标 · 240B/req):<br/>实时计算四因子加权账单: Bill = 1.0*T_miss + 0.2*T_hit + 4.0*T_out<br/>触发部门预算限流 & 拦截 >15 步死循环 Agent (砍掉 28.3% 算力浪费 = 省 86x H200!)"]
        C2["轨 B (Tail-Based 自适应载荷采样):<br/>100% 慢请求/报错/点踩/低置信样本 + 5% 正常请求 (共 8.2% 完整 Prompt/Response)"]
        S1 & S2 & S3 --> C1 & C2
    end

    subgraph Storage["3. ClickHouse 列存底座与夜间潮汐 LLM-as-a-Judge 质量闭环"]
        D1["ClickHouse (ZSTD 12.4x 压缩) + Grafana FinOps/SLA 全景大盘<br/>3 年全栈可观测成本从商业 APM $195万 压至 $23.0万 (-88.2%)"]
        D2["夜间潮汐质量评测池 (21:00-07:00 零成本借用空闲推理卡 #793)<br/>运行 70B Judge 对 8.2% 样本打分 (Faithfulness / Hallucination) -> 省去 30x 专用评测卡 ($236.3万)"]
        C1 --> D1
        C2 --> D1 & D2
    end

    style Collector fill:#eff6ff,stroke:#2563eb,stroke-width:2px
    style Storage fill:#ecfdf5,stroke:#059669,stroke-width:2px
```

---

## 4. 四种企业 AI 可观测性与 FinOps 治理方案定量对比矩阵（`304× H200` 基线平台 · `2,000 QPS`）

| 评估指标 | 方案 A：粗放共享大锅饭 (`No Chargeback`) | 方案 B：全量日志上商业 APM + 白天 `100%` 同步 Judge | 方案 C：仅采集主机硬件监控 (`Infra Metrics Only`) | 方案 D：**`OTel + ClickHouse` 自适应采样 + 加权 FinOps 熔断 + 夜间潮汐 Judge** ✅ |
|---|---|---|---|---|
| **3 年日志存储与 APM 授权成本** | `$18.0万` | **`$195.0万` ❌**（`6TB/天` 全量载荷） | `$24.0万` | **`$23.0万` ✅（省 `-88.2%`）** |
| **线上 `LLM-as-a-Judge` 专用卡成本** | `$0`（无质量监控） | **`$236.3万` ❌（白天占 `30× H200`）** | `$0`（无质量监控） | **`$0` ✅（`8.2%` 样本由夜间空闲推理卡免费跑完）** |
| **部门死循环与未缓存算力浪费率** | **`31.5%` ❌（浪费 `96× H200`）** | `18.0%`（浪费 `55× H200`） | `28.0%`（浪费 `85× H200`） | **`3.2%` ✅（仅残余 `9.6` 卡损耗，直接省回 `86× H200 = $677.3万`！）** |
| **支撑同等真实业务所需总卡数** | `304× H200` | `334× H200`（含 30 张评测卡） | `296× H200` | **`218× H200` ✅（少买 `86–116` 张 H200！）** |
| **3 年可观测+评测+浪费算力总开销** | **`$774.0万`** ❌ | **`$864.8万`** ❌ | **`$685.5万`** | **`$98.6万` ✅（3 年净省 `$675.4万 – $766.2万`！）** |

---

## 5. 生产落地核对清单（Pre-Production Solution Architect Checklist）

- [ ] **1. 强制在网关与推理引擎间贯通 `OpenTelemetry GenAI` 标准属性**：每条请求必须携带 `gen_ai.tenant.id`、`gen_ai.usage.input_tokens`、`gen_ai.usage.cached_tokens`、`gen_ai.usage.thinking_tokens` 与 `gen_ai.latency.ttft_ms`。
- [ ] **2. 实施“缓存命中打 2 折、Decode 输出按 4 倍计费”的内部加权 FinOps 账单**：用财务杠杆倒逼全部 45 个业务部门主动对齐静态系统提示词前缀并开启 `<think>` 预算门禁（`#806`）。
- [ ] **3. 将 `LLM-as-a-Judge` 质量评测 100% 移出白天实时关键路径**：采用“尾部异常 100% + 正常 5% 抽样”投递至夜间潮汐队列执行离线/准实时打分。
