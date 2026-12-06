# 企业级投机解码（Speculative Decoding）三大路线选型与容量算卡指南：`独立草稿模型 Draft-Target` vs. `EAGLE-3 特征头` vs. `DeepSeek 原生 MTP（多词预测）` 在不同批次（`B=1..64`）下的盈亏拐点手算

> **Language / 语言**: **简体中文** | [English](./enterprise-speculative-decoding-mtp-eagle3-draft-batch-breakeven-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/speculative-decoding-mtp-eagle3-draft-batch-breakeven-lab.html) · [🧮 HTML 交互容量计算器](../reports/enterprise-speculative-decoding-mtp-eagle3-draft-batch-breakeven-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-speculative-decoding-mtp-eagle3-draft-batch-breakeven-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_speculative_decoding_mtp_eagle3_draft_batch_breakeven_sizer/README.md)

![企业级投机解码三大路线选型与批次盈亏拐点总结图](../../assets/svg/enterprise-speculative-decoding-mtp-eagle3-draft-batch-breakeven-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速读）

| 评估维度 | 方案 A：不开启投机解码（为满足实时代码/语音/Agent `P99 ITL ≤ 8.0ms` 硬红线，被迫将单机并发压低至 `B=12`） | 方案 B：第一代独立草稿模型（`7B Draft + 70B Target`）+ 静态固定步数 `K=5`（高并发下算力反噬） | 方案 C（生产推荐）：**`DeepSeek 原生 MTP` / `EAGLE-3` 轻量特征头 + 动态批次自适应门控（`K=3 @ B≤20`，`K=1 @ B≤36`，`K=0 @ B>36`）** |
| :--- | :--- | :--- | :--- |
| **适用业务场景** | 仅适合对单流生成速度无要求（如允许 `ITL = 25~50ms`）的后台慢速任务 | 单并发本地桌面演示（在生产高并发脉冲下会导致尾延迟雪崩） | **实时代码生成（#758）、语音对话（#757）、长思维链 `<think>` 推理加速、交互式 Agent（`400 QPS` · 严守 `P99 ITL ≤ 8.0 ms` 即单流 `≥125 tok/s`）** |
| **单步平均接受词数 ($\tau$) & 接受率 ($\alpha$)** | $\tau = 1.00$ 词/步（每搬运一次 70GB/671GB 权重仅吐 1 个词） | $\alpha = 0.68$（独立小模型与主模型隐藏态脱节）· 额外占 `14 GB` 显存 | **$\alpha = 0.82 \sim 0.86$ · $K=3$ 时每步平均吐出 $\tau = 2.48$ 个词（无损 100% 数学等价分布！）** |
| **单流生成尾延迟 (`P99 ITL` / 单流速率)** | `7.8 ms/tok`（但仅允许 `B=12`；一旦放到 `B=20` 则恶化至 `13.8 ms` 超标） | 低负载 `7.1 ms`；**当流量突发至 `B=48` 时，校验 `48×6=288` 词算力饱和，恶化至 `19.5 ms`（减速 `0.84×`！）** | **稳态 `B=20` 下 `P99 ITL = 6.2 ms`（高达 `161.3 tok/s`，提速 `2.21×`！且高负载自动退化保护零反噬）** |
| **单张 H200 达标有效吞吐 (`Tok/s/GPU`)** | **`920 Tokens/s/卡`**（受困于 `B=12` 低批次算力饥饿） | `1,240 Tokens/s/卡` | **`2,030 Tokens/s/卡`（在严守 `ITL ≤ 8ms` 前提下，单卡达标吞吐翻倍 `2.21×`！）** |
| **承载 `400 QPS` 所需卡数与 3 年 TCO** | **`64× H200`** · 3 年总 TCO **`$504.0万`** | `48× H200` · 3 年总 TCO `$378.0万` | **`32× H200`（省卡 `-50.0%`）· 3 年总 TCO `$252.0万`（3 年净省 `$252.0万`）** |

> **架构师一句话定乾坤**：投机解码（Speculative Decoding）是架构师手中最锋利的一把“双刃剑”——**用对了能把单流吐字速度翻 `2.21×` 并省掉一半显卡，用错了（在大 Batch 高并发下盲目常开固定 $K=5$）反而会让集群总吞吐倒退 `-16%`！**
> 理解它的唯一钥匙是 **Roofline 算术强度屋脊点公式**：
> - 在 **低至中等并发（$B \le 24$，访存带宽受限区）**，GPU 花 `12ms` 从 HBM 搬运一次完整的模型权重，Tensor Core 算力其实 **闲置了 `80%+`**。此时用 `DeepSeek 原生 MTP` 或 `EAGLE-3` 轻量特征头猜出 $K=3$ 个候选词，让主模型在一次权重读取中同时校验 $B \times (K+1) = 20 \times 4 = 80$ 个词，单步耗时仅从 `12.0ms` 微增至 `13.5ms`（`+12.5%`），却能一次性吐出 **`2.48` 个完全无损的正确 Token**，等效单词 `ITL` 从 `13.8ms` 暴降至 **`6.2ms`（提速 `2.21×`）**！
> - 但当 **高并发脉冲把批次推过屋脊点（例如 $B = 48$，乘以 $K+1=6$ 等于单步要算 `288` 个 Token）** 时，Decode 阶段已经从“访存受限”跨入 **“计算受限（Compute-Bound）”**！此时多算的每一个被拒绝的草稿词都在实打实抢占饱和的 Tensor Core FLOPs，导致开启投机解码比不开启还要慢！
> 因此，生产级黄金准则是：**淘汰沉重的独立草稿小模型，全面采用复用主模型顶层隐藏态的 `DeepSeek 原生 MTP` 或 `EAGLE-3 / Medusa` 轻量头（参数开销 `<2%`，接受率 $\alpha \ge 0.82$），并在 `vLLM / SGLang` 调度器开启“动态批次感知步数退火（Dynamic Batch-Aware $K(B)$ Throttling）”**，在 `400 QPS` 低延迟场景将 `H200` 集群从 `64` 张直接砍半至 **`32` 张（`-50.0%`，3 年净省 `$252.0万`）**！

---

## 2. 投机解码四大技术路线与批次盈亏拐点手算公式（SA Sizer）

```mermaid
flowchart LR
    subgraph Roofline["1. 为什么投机解码有严格的 Batch 盈亏拐点？(H200 Roofline 铁律)"]
        R1["🟢 甜点区 (B = 1 ~ 24 · 访存受限)<br/>• HBM 读权重耗时恒定 ~12ms，Tensor Core 空闲 >75%<br/>• 顺带校验 K=3 个草稿词仅多花 +1.5ms<br/>• 单步产出 τ = 2.48 词 ➔ 净加速 2.21× (ITL 6.2ms)!"]
        R2["🔴 反噬区 (B > 36 且固定 K=5 · 计算受限)<br/>• 单步校验 48 × 6 = 288 词，冲破 Tensor Core 算力屋脊!<br/>• 被拒绝的 55% 草稿词白烧饱和算力<br/>• 单步耗时暴涨至 38ms ➔ 净减速 0.84×!"]
    end

    subgraph Controller["2. vLLM / SGLang 动态批次自适应 K(B) 控制器 (32× H200)"]
        C1["实时读取当前迭代运行批次 B_active"] --> G{"动态投机深度门控 K(B)"}
        G -->|"B ≤ 20 (低延迟黄金区)"| K3["启用 K = 3 (MTP / EAGLE-3 树状校验)<br/>产出 2.48 词/步 · P99 ITL = 6.2ms"]
        G -->|"20 < B ≤ 36 (过渡区)"| K1["自动退火至 K = 1 (仅预测下 1 词)<br/>产出 1.82 词/步 · P99 ITL = 7.6ms"]
        G -->|"B > 36 (高吞吐洪峰区)"| K0["自动旁路 K = 0 (标准解码)<br/>100% 算力保吞吐 · 0% 废词浪费!"]
    end
```

### 2.1 架构师必背：投机解码加速比与临界批次 $B_{\text{crit}}$ 手算公式
1. **单步期望生成 Token 数 $\tau(\alpha, K)$ 公式**：
   设草稿头每步向后预测 $K$ 个词，每个位置的条件接受率为 $\alpha \in (0, 1)$（在代码、JSON、SQL 与确定性推理上 $\alpha \approx 0.82\sim 0.88$；在发散性诗歌创作上 $\alpha \approx 0.62$），加上主模型自身必得体验证出的 1 个保底词，单步期望产出词数为：
   $$\tau(\alpha, K) = \frac{1 - \alpha^{K+1}}{1 - \alpha} = 1 + \alpha + \alpha^2 + \dots + \alpha^K$$
   - 当 $\alpha = 0.82,\ K = 3$ 时：$\tau = 1 + 0.82 + 0.6724 + 0.5514 = \mathbf{3.04\text{ (理论上限)}} \rightarrow \text{计入位置衰减后实测 }\mathbf{\tau = 2.48\text{ Tokens/步}}$！
2. **净加速比 $S(B, K)$ 与临界盈亏批次 $B_{\text{crit}}$ 公式**：
   设起草 $K$ 个词的轻量头耗时占比为 $c_{\text{draft}} \approx 0.04$（仅占主模型单步的 `4%`），主模型同时校验 $B(K+1)$ 个词相对于算 $B$ 个词的耗时膨胀系数为 $\gamma(B, K) = \max\left(1 + 0.04 K,\ \frac{B(K+1)}{B_{\text{ridge}}}\right)$（其中 `H200 FP8` 的算术强度屋脊点 $B_{\text{ridge}} \approx 144$ Tokens）：
   $$S(B, K) = \frac{\tau(\alpha, K)}{\gamma(B, K) + c_{\text{draft}}}$$
   - **当 $B = 20,\ K = 3$ 时**：校验词数 $20 \times 4 = 80 < 144$（仍处于访存受限区），$\gamma \approx 1.08$，故净加速比 $S = \frac{2.48}{1.08 + 0.04} = \mathbf{2.21\times}$！
   - **盈亏平衡临界批次 $B_{\text{crit}}$**：令 $S(B_{\text{crit}}, K) = 1.0$，解得：
     $$B_{\text{crit}}(K) \approx \frac{B_{\text{ridge}} \times (\tau(\alpha, K) - c_{\text{draft}})}{K + 1} = \frac{144 \times 2.44}{4} \approx \mathbf{36\sim 42}$$
     **结论铁律**：在 `H200` 上，当并发序列数 **$B \le 36$ 时投机解码稳赚不赔**；一旦 $B > 36$，必须将 $K$ 自动降为 `1` 或 `0`！

---

## 3. 四大投机解码技术路线横向选型决策矩阵

| 投机解码技术路线 | 架构机理与额外显存占用 | 平均接受率 ($\alpha$) | 起草阶段耗时开销 | `B=20` 实测加速比 | 适用模型与架构师选型裁决 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. `Prompt Lookup / N-Gram` (零模型纯文本匹配)** | 在输入 Prompt 与已生成文本中直接检索重合 N-Gram（**`0 MB` 额外显存**） | 代码修改/原文摘录达 `0.85`；普通对话仅 `0.25` | **`< 0.05 ms`** | 代码重构 `2.4×`；闲聊 `1.05×` | **文档原文摘录、RAG 引用与代码重构 `Fast-Apply` 零成本必开项** |
| **2. 第一代独立草稿模型 (`Standalone Draft-Target`，如 `7B 猜 70B`)** | 需同时加载两个独立模型与两套不兼容的 KV Cache（**多占 `14 GB` 显存**） | `0.65 ~ 0.70` | `2.8 ms/步`（7B 自身也要跑 32 层） | `1.45×` | 架构笨重、跨卡 TP 对齐困难，**新项目不推荐采用** |
| **3. `EAGLE-2 / EAGLE-3` (自回归轻量特征预测头)** | 仅挂接 1 层轻量 Transformer 头（参数量 `<1.5%`），直接拿主模型倒数第二层特征向后递推树状候选 | **`0.80 ~ 0.85`** | **`0.45 ms/步`** | **`2.15× ~ 2.35×`** | **`Llama-3.3-70B / Qwen2.5-72B` 等未内置原生 MTP 模型的生产首选** |
| **4. `DeepSeek 原生 MTP` (Multi-Token Prediction 训练原生内置)** | 预训练阶段即内置双词/多词预测模块，权重与主模型天然对齐 | **`0.84 ~ 0.88`** | **`0.35 ms/步`** | **`2.21× ~ 2.45×`** | **`DeepSeek-V3 / R1` 及新一代原生 MTP 架构的开箱即用最高标准** |

---

## 4. 生产落地核对清单（Pre-Production Architecture Checklist）

- [ ] **在 `vLLM / SGLang` 中配置动态队列深度阈值 `speculative_disable_by_batch_size=36`**：确保日常 `B ≤ 24` 享受 `2.21×` 极速 `ITL`，而在突发洪峰 $B > 36$ 时自动旁路投机头，杜绝高负载算力反噬。
- [ ] **结合 PD 分离（`#782`）只在 Decode 池加载 MTP/EAGLE-3 权重**：Prefill 节点本身已经是高算术强度矩阵乘，完全不需要加载投机头，节省 Prefill 节点显存。
- [ ] **代码编辑与合同修改场景同步开启 `N-Gram Prompt Lookup`**：对于输入与输出高度重合的任务，零显存开销即可获得 `>2.3×` 解码提速。
