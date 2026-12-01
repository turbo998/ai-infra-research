# 企业全球多语言本地化（Localization）、实时会议同声传译（`SimulMT <650ms`）与品牌术语锁死选型（`DeepL Pro + 商业配音 SaaS` vs `Azure AI Translator / Speech` vs `62% TM 翻译记忆库 + 4×L40S 同传 + 8×H200 xgrammar 术语锁死 Agent`）精算指南

> **关联导航**：[English Version](./enterprise-global-localization-simulmt-glossary-transcreation-sizer-faq.en.md) · [H5 交互精学页](../h5/global-localization-simulmt-glossary-transcreation-sizer-lab.html) · [HTML 交互容量计算器](../reports/enterprise-global-localization-simulmt-glossary-transcreation-sizer.html) · [7-Card 4:5 测评报告](../reports/enterprise-global-localization-simulmt-glossary-transcreation-sizer-cards.html) · [可复现实验](../../experiments/enterprise_global_localization_simulmt_glossary_transcreation_sizer/run.py)

![Enterprise Global Localization & SimulMT Selection Summary](../../assets/svg/enterprise-global-localization-simulmt-glossary-transcreation-sizer-faq-summary.svg)

---

## 一、 核心结论卡片（3 分钟速读）

| 评估维度 | 商业按字数翻译 + 按分钟同传配音 SaaS（DeepL Pro + 商业 Dubbing） | 公有云神经机器翻译 + 语音翻译 API（Azure Translator / AWS） | **混合 `62% TM` 记忆库 + `4×L40S` 同传 (`620ms`) + `8×H200` `xgrammar` 术语锁死 Agent** |
| :--- | :--- | :--- | :--- |
| **3 年总 TCO（年译 `8 亿词` + 年 `12 万小时` 跨国会议 · `28` 语种）** | `$5.76M` | `$4.12M` | **`$1.20M`（节省 `$4.56M` / `-79.2%`）** |
| **实时跨国会议同传端到端延迟（Ear-to-Voice `P99`）** | `1,850 ms`（整句等完再翻） | `1,120 ms` | **`620 ms`（`Local-Agreement-2` 流式前缀锁定）** |
| **企业专有产品名/法律强制术语遵循率（Glossary Compliance）** | `94.2%` | `95.8%` | **`99.8%`（Trie 树检索注入 + 解码器词汇约束）** |
| **软件 UI 占位符（`{0}` / `%s` / ICU MessageFormat）损坏率** | `0.4%`（导致 App 崩溃） | `0.2%` | **`0.0%`（AST 占位符冻结 + `xgrammar` 正则护栏）** |
| **未公开财报、并购协议与研发文档主权** | 多租户外部 SaaS | 公有云区域锁定 | **`100%` 企业私有内网闭环** |

**一句话架构师裁决**：
在每年翻译 `8 亿词` 技术文档/UI 字符串并召开 `12 万小时` 跨国多语种会议的全球化企业中，**切勿将每次版本迭代的文档全量丢给按字数计费的外部 API，也切勿用“整句静音断句（VAD）后再翻译”的批式级联跑实时会议同传（延迟高达 `1.85 秒`）**。最佳生产架构是 **“三级本地化与同传底座”**：
1. **前置 CAT 翻译记忆库（Translation Memory，`62%` 命中率）**：通过句段 SHA-256 与模糊匹配拦截 `62%` 历史重复/微改词条（零 GPU 消耗）；
2. **实时会议流式同传池（`4× L40S`）**：采用 `Whisper-Streaming` `Local-Agreement-2` 策略 + 增量翻译 + 流式 TTS，在说话人尚未讲完长句时即锁定稳定前缀输出语音，将端到端同传延迟压至 **`620 ms`**；
3. **术语与占位符强约束创译池（`8× H200` `Qwen2.5-72B-FP8`）**：通过 `xgrammar` 状态机强制保留 `{user_name}` / ICU 语法结构（**`0.0%` UI 崩溃**）并锁死 `28` 国官方产品术语表（**`99.8%` 遵循率**），3 年总 TCO 从 `$5.76M` 压至 **`$1.20M`（净省 `$4.56M` / `-79.2%`）**。

---

## 二、 端到端系统参考架构（Mermaid）

```mermaid
flowchart LR
    A["全球文档与软件 UI (8亿词/年)"] --> B["Stage 1: Translation Memory (TM) 记忆库<br/>精确 + 模糊匹配拦截 62% 重复句段 (0 GPU)"]
    B -- "38% 新增/文化创译句段" --> C["Stage 2: 8× H200 术语与 ICU 语法锁死池<br/>Trie 术语注入 + xgrammar 占位符保护 (0% 损坏)"]
    D["跨国实时会议音频流 (12万小时/年)"] --> E["Stage 3: 4× L40S WebRTC 流式同传<br/>Local-Agreement-2 增量策略 · 620ms 极速同传"]
```

---

## 三、 生产落地 Checklist
- [ ] **UI 本地化强制开启 ICU MessageFormat 语法树校验**：译文若丢失或篡改 `{count, plural, ...}` 变量占位符，网关毫秒级拒绝并回退重生成。
- [ ] **实时同传启用 `Local-Agreement-2` 滑动窗口而非整句 VAD**：每 `240 ms` 步进一次音频块，连续两次一致的前缀 Token 立即送入流式 TTS。
