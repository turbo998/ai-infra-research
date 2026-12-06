# 企业级大模型结构化输出（`XGrammar / llguidance`）与流式零延迟安全护栏（`Streaming Speculative Guardrails`）选型算卡指南（#803）

> **Language / 语言**: **简体中文** | [English](./enterprise-structured-output-xgrammar-llguidance-and-streaming-guardrails-sizer-faq.en.md) · [📱 打开交互式 H5 精读与结构化/护栏算卡沙盘](../h5/structured-output-xgrammar-llguidance-and-streaming-guardrails-lab.html) · [🧮 打开独立交互计算器 (Sizer)](../reports/enterprise-structured-output-xgrammar-llguidance-and-streaming-guardrails-sizer.html) · [🃏 查看 7-Card 4:5 评测报告](../reports/enterprise-structured-output-xgrammar-llguidance-and-streaming-guardrails-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_structured_output_xgrammar_llguidance_and_streaming_guardrails_sizer/README.md) · [返回总目录](../full-catalog-zh.md)

![企业级结构化输出 XGrammar/llguidance 与流式投机安全护栏选型及容量算卡总览](../../assets/svg/enterprise-structured-output-xgrammar-llguidance-and-streaming-guardrails-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速览）

| 评估维度 | 方案 A：事后正则解析 + 失败重生成 (`Prompt Retry` + 串行 `8B LLM` 前后置护栏) | 方案 B：第一代全词表动态正则掩码 (`Naive Regex FSM` + 串行输入护栏) | 方案 C：`XGrammar` 编译掩码 + 串行阻塞式前后置护栏 | 方案 D：**`XGrammar / llguidance` (`38μs` 下推自动机位掩码) + 并行投机输入护栏 + 流式滑窗输出护栏 (`2× H200 MIG`)** ✅ |
|---|---|---|---|---|
| **目标企业 Agent 场景（可调基准）** | **`1,000 QPS` 多步 MCP 工具调用与严格 JSON Schema 生成**（词表大小 $V = 128,256$，嵌套 Schema 含枚举/正则约束，要求 `100%` 语法合法且越狱/PII 零泄漏） | 同左（试图每步在 CPU 上遍历 12.8 万词表生成掩码，阻塞 GPU Decode 流水线） | 同左（解决了 JSON 语法掩码开销，但前后各串行调一次 `8B` 护栏模型导致首字延迟翻倍） | 同左（自适应词表分块预编译 + 异步 CPU-GPU 掩码重叠 + 输入护栏与主模型 Prefill 并行并发启动） |
| **JSON / 工具 Schema 首次生成合法率** | **`88.2%`** ❌（`11.8%` 格式残缺或字段类型错误，触发重生成浪费 **`18.5%` 总算力**） | **`100.0%`** | **`100.0%`** | **`100.0%` ✅（在 Logits 采样前将非法 Token 概率硬置为 $-\infty$，零重试浪费！）** |
| **每词结构化约束掩码开销 (`ms/tok`)** | `0 ms/tok`（但失败重试使长尾延迟翻 `2.4×`） | **`+14.50 ms / tok` ❌**（动态遍历 `128,256` 词表严重拖慢 GPU） | **`+0.04 ms / tok` ✅** | **`+0.038 ms / tok` (`38 微秒`，且与上一步 GPU Kernel 异步重叠，暴露开销 `< 0.01ms`！)** |
| **安全护栏增加的首字延迟 (`Added TTFT`)** | **`+380 ms` ❌**（前置 `190ms` + 生成完再过一次后置 `190ms` 才敢返回首字） | **`+190 ms` ❌** | **`+190 ms` ❌** | **`+0.0 ms` ✅（`14ms` 输入护栏在 `MIG 1g.18gb` 上与主模型 `160ms` Prefill 并行跑完；输出按 `32-tok` 滑窗异步流式校验）** |
| **端到端延迟 (`P99 TTFT` / `P99 ITL`)** | `640 ms` ❌ / `18.2 ms` ❌ | `350 ms` ⚠️ / `24.8 ms` ❌ | `350 ms` ⚠️ / `10.4 ms` ✅ | **`160 ms` ✅（快 `4.0×`） / `10.4 ms` ✅（`96.2 tok/s`）** |
| **承载 `1,000 QPS` 所需总卡数与 3 年 TCO** | **`80× H200`**（`56` 主模型含重试冗余 + `24` 串行 `8B` 护栏卡 = **`$630.0万`**） | **`88× H200`**（被 `+14.5ms` 掩码拖慢 Decode 吞吐 = **`$693.0万`**） | **`56× H200`**（`44` 主模型 + `12` 护栏卡 = **`$441.0万`**） | **`46× H200`（`44` 主模型零重试 + `2× H200 硬件 MIG` 承载轻量双层护栏 = `$362.3万`，3 年净省 `$267.8万 / -42.5%`）** |

---

## 2. 灵魂拷问 Q&A：为什么加上“100% 严格 JSON 约束”和“输入输出安全护栏”后，原本 160ms 的极速推理瞬间变成了 640ms 的慢牛？（Real-World Pain Points）

### Q1：为什么第一代受限解码（`Naive FSM Guided Decoding`）会让每生成一个 Token 慢上 `14.5 ms`，而 `XGrammar / llguidance` 能将其压到 `38 微秒`（快 `380×`）？
在 `Llama-3 / DeepSeek / Qwen` 等现代大模型中，词表大小高达 **$V = 128,256 \text{ – } 152,064$**，且单个子词 Token 往往跨越多个 JSON 语法边界（例如一个 Token `"{\n  \"` 同时包含左花括号、换行、缩进和双引号）：

1. **第一代朴素正则状态机（`Naive Token-Level FSM`）的死穴**：
   - 在每个 Decode 步，若在 CPU 上针对当前状态动态扫描全部 `128,256` 个 Token 能否合法拼接，或者为复杂嵌套递归语法（Context-Free Grammar, CFG）构造巨型状态图，单步 CPU 掩码生成就要耗时 **`12–16 ms`**，比 GPU 算完整个 70B 模型一步的时间（`10.3 ms`）还要长！GPU 全程都在空等 CPU 传回掩码位图（Bitmask）！
2. **`XGrammar / llguidance` 的两大核心突破（下推自动机 PDA + 自适应词表预分离）**：
   - **突破 ①（将 `99.1%` 的上下文无关掩码提前预编译）**：将全部 `128,256` 个 Token 划分为两类——**`99.1%` 的上下文无关确定性 Token（Context-Independent Tokens，在任何堆栈状态下合法性固定，直接预先打成紧凑 `uint32` 位掩码常驻缓存）**，以及 **仅占 `< 0.9%`（不到 `1,100` 个）的跨边界上下文相关 Token（Context-Dependent Tokens）**；
   - **突破 ②（`38 微秒` 增量下推自动机 + CPU/GPU 流水线完全重叠）**：运行时每步只需在 CPU 上检查那 `< 1,100` 个边界 Token（仅耗时 **`38 微秒 = 0.038 ms`**），并在 GPU 还在计算第 $t$ 步 Transformer 层时，**CPU 早已提前算好第 $t$ 步的 `16 KB` Bitmask 并通过异步 DMA 拷入显存**，使 GPU 侧感知的额外延迟低于 **`0.04 ms/tok`（损耗 `< 0.4%`）**，同时彻底消灭 `11.8%` 的 JSON 语法报错重试（在 `1,000 QPS` 下直接省下 **`12` 张用于跑重试流量的 H200 = `$94.5万`**）！

### Q2：如何在不增加 `1 毫秒` 首字延迟（`+0.0 ms TTFT`）的前提下，实现 `100%` 输入越狱/注入拦截与输出敏感信息（PII）实时熔断？
1. **打破“先过安检、再进车站”的串行阻塞思维（`Parallel Speculative Input Guardrail`）**：
   - 传统网关先调用一次 `8B` 安全模型（耗时 `190 ms`），确认安全后才把请求发给 `70B/671B` 主模型做 Prefill（`160 ms`），白白把 `TTFT` 拉长到 `350 ms`；
   - **并行投机护栏架构**：网关收到请求瞬间，**同时向“主模型 Prefill 池”和“部署在 `2× H200 硬件 MIG (1g.18gb)` 上的微秒级 `Prompt-Shield + Llama-Guard-3-1B INT8` 池”并发发送请求**！
   - 护栏模型在 **`14.0 ms`** 内即返回安全判定（而此时主模型才刚刚做完前 5 层的 Prefill）；若判定为 `99.4%` 的正常请求，主模型在 `160 ms` 完成 Prefill 后**零等待立即吐出第 1 个 Token（`Added TTFT = 0.0 ms`！）**；仅在遇到 `0.6%` 的恶意越狱请求时，网关在 `14 ms` 处直接发信号取消主模型正在进行的 Prefill！
2. **输出端：从“整篇答完再审”改为“32-Token 异步流式滑动窗口审计（`Streaming Sliding-Window Output Shield`）”**：
   - 主模型边向客户端流式推送 Token，边按每 **`32` 个 Token（带 `8` Token 上下文重叠窗口）** 异步旁路投递给 `MIG` 护栏实例做 PII/合规扫描（耗时仅 `4.2 ms`）；一旦发现违规趋势立即截断 SSE 流并替换为合规提示，既保障流式打字机丝滑体验，又将护栏硬件从 `24× H200` 压缩至 **`2× H200 硬件 MIG`（省下 `22` 张卡 = `$173.3万`）**！

---

## 3. 企业级零开销结构化输出（`XGrammar`）与并行投机流式护栏参考架构图

```mermaid
flowchart TD
    subgraph Req["1. 企业 Agent 生产请求 (1,000 QPS · 严格 JSON Schema / MCP 工具调用)"]
        A["用户输入 + 复杂嵌套 JSON Schema 定义"]
    end

    subgraph Parallel["2. 输入侧：并行投机护栏与语法预编译 (+0.0ms 首字延迟开销!)"]
        direction LR
        P1["路径 A (主模型通道 · 160ms):<br/>1. XGrammar 命中 Schema 编译缓存 (0.02ms)<br/>2. 44x H200 主模型立即启动 Prefill"]
        P2["路径 B (并行安全护栏 · 仅 14.0ms):<br/>2x H200 硬件 MIG (1g.18gb)<br/>运行 Prompt-Shield + Llama-Guard-1B INT8"]
        A --> P1 & P2
    end

    subgraph Gate["3. 14ms 投机汇合门禁 (Speculative Commit Gate)"]
        G1{"14ms 处护栏判定结果?"}
        P2 --> G1
        P1 --> G1
        G1 -- "99.4% 安全通过 (零等待继续)" --> D1
        G1 -- "0.6% 越狱/注入拦截" --> Abort["在 14ms 处立即中止主模型 Prefill<br/>并返回安全拒答 (仅耗 <9% Prefill 算力)"]
    end

    subgraph Decode["4. 输出侧：CPU-GPU 异步重叠位掩码解码 + 32-Token 流式滑窗审计"]
        D1["GPU 执行第 t 步 Transformer 层 (10.36ms)<br/>|| 同时 CPU 增量下推自动机在 38μs 内算完第 t 步 128K 词表 Bitmask<br/>-> 采样前原地掩码非法 Token (-∞) -> 100.0% 合法 JSON (零重试浪费!)"]
        D2["旁路每 32 Tokens 触发一次 MIG 流式合规/PII 滑窗扫描 (4.2ms)<br/>总 P99 TTFT = 160ms · P99 ITL = 10.4ms · 3年总 TCO $362.3万 (省 $267.8万)"]
        D1 --> D2
    end

    style Parallel fill:#eff6ff,stroke:#2563eb,stroke-width:2px
    style Decode fill:#ecfdf5,stroke:#059669,stroke-width:2px
```

---

## 4. 四种结构化输出与安全护栏组合方案定量对比矩阵（`1,000 QPS` · $V = 128,256$）

| 评估指标 | 方案 A：事后解析重试 + 串行 `8B` 护栏 | 方案 B：第一代动态 FSM 掩码 + 串行护栏 | 方案 C：`XGrammar` + 串行阻塞式护栏 | 方案 D：**`XGrammar / llguidance` (`38μs`) + 并行投机流式护栏 (`2× H200 MIG`)** ✅ |
|---|---|---|---|---|
| **JSON Schema 一次生成合法率** | `88.2%` ❌（`11.8%` 失败重跑） | `100.0%` | `100.0%` | **`100.0%` ✅（零重试算力浪费）** |
| **每 Token 语法掩码开销 (`ms/tok`)** | `0 ms`（但重试耗掉 `+18.5%` 算力） | **`+14.50 ms / tok` ❌** | `+0.04 ms / tok` | **`+0.038 ms / tok`（异步重叠后暴露 `<0.01ms`）** ✅ |
| **护栏引入的额外首字延迟 (`+TTFT`)** | **`+380.0 ms` ❌**（前后双串行） | `+190.0 ms` ❌ | `+190.0 ms` ❌ | **`+0.0 ms` ✅（`14ms` 护栏完全隐藏在 `160ms` Prefill 内）** |
| **端到端 `P99 TTFT` / `P99 ITL`** | `640 ms` ❌ / `18.2 ms` ❌ | `350 ms` ⚠️ / `24.8 ms` ❌ | `350 ms` ⚠️ / `10.4 ms` | **`160 ms` ✅ / `10.4 ms` ✅（`96.2 tok/s`）** |
| **主模型卡数 + 护栏卡数** | `56` 主 + `24` 护栏 = `80× H200` | `76` 主 + `12` 护栏 = `88× H200` | `44` 主 + `12` 护栏 = `56× H200` | **`44` 主 + `2× H200 (MIG)` = `46× H200`（省 `34` 张卡 / `-42.5%`）** |
| **3 年总拥有成本 (3-Yr TCO)** | `$630.0万` | `$693.0万` | `$441.0万` | **`$362.3万`（3 年累计净省 `$267.8万 / -42.5%`）** |

---

## 5. 生产落地核对清单（Pre-Production Solution Architect Checklist）

- [ ] **1. 生产环境全面启用 `vLLM / SGLang` 内置的 `XGrammar` 或 `llguidance` 后端**：彻底废弃靠 Prompt 叮嘱“请只输出 JSON”再事后 `json.loads()` 重试的原始做法，将工具调用语法错误率永久清零。
- [ ] **2. 为高频固定 JSON Schema 开启编译缓存（`Compiled Grammar Cache`）**：避免每次请求重复编译 JSON Schema 到下推自动机字节码。
- [ ] **3. 将输入护栏改为与主模型 Prefill 并行投机执行（`Speculative Input Shield`）**：在网关层并发发起护栏检测（`14ms`）与主模型 Prefill（`160ms`），实现 **`0 ms` 额外首字延迟**。
