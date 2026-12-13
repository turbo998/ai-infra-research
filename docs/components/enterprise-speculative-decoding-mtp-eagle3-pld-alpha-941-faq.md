# 企业级投机解码全家族选型（`DeepSeek 原生 MTP` vs. `EAGLE-3` vs. `0GB Prompt Lookup PLD` vs. `独立 Draft 小模型`）与接受率 $\alpha$、期望出词 $\mathbb{E}[\tau]$ 手算指南（`#941`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-speculative-decoding-mtp-eagle3-pld-alpha-941-faq.en.md`)](enterprise-speculative-decoding-mtp-eagle3-pld-alpha-941-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#556`)**: **[打开投机解码接受率 α、期望出词 E[τ]、Little's Law 显存缩减与 B=48 关断线 H5 沙盘](../h5/speculative-decoding-mtp-eagle3-pld-alpha-941-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-speculative-decoding-mtp-eagle3-pld-alpha-941-sizer.html](../reports/enterprise-speculative-decoding-mtp-eagle3-pld-alpha-941-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-speculative-decoding-mtp-eagle3-pld-alpha-941-cards.html](../reports/enterprise-speculative-decoding-mtp-eagle3-pld-alpha-941-cards.html)**
> 🔗 **关联教程 (Related H5 Academy)**: [05 并行与加速](../h5-academy/05-parallelism-acceleration.html) · [投机解码基础 (`#849`)](enterprise-speculative-decoding-mtp-eagle3-pld-acceptance-alpha-sizer-faq.md)

![Enterprise Speculative Decoding Family & Acceptance Alpha Sizer Summary](../../assets/svg/enterprise-speculative-decoding-mtp-eagle3-pld-alpha-941-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟读懂投机解码）

为什么自回归大模型（Autoregressive Decode）在单用户或中低并发下那么慢且浪费算力？**因为每生成 1 个词就要把几百 GB 的模型权重从 HBM 读进寄存器一次，而 GPU 算力（Tensor Core）有 `85%+` 在干等显存搬运！** 投机解码（Speculative Decoding）的核心思想是：**既然搬一次权重可以顺便并行算 `4~8` 个 Token 而不怎么增加耗时，那就先用极轻量的草稿器（Drafter）猜出 $K=3\sim 5$ 个候选词，再让主模型搬一次权重同时验证它们，而且通过拒绝采样（Rejection Sampling）保证输出分布与原模型 100% 数学无损等价！**

面向 **Cloud & AI Solution Architect**，本篇彻底讲透四大投机解码方案选型、期望出词公式 $\mathbb{E}[\tau]$，以及极少有人意识到的 **“投机解码通过 Little's Law 反向砍掉 `-59.1%` 在途 KV 显存”** 的第二重红利：

1. **彻底淘汰笨重的“独立 7B 小模型 Draft-Target”，全面转向三大现代零/轻开销方案**：
   - **① `Prompt Lookup Decoding (PLD / N-Gram)`（`0 GB` 额外显存，`0` 神经网络开销）**：直接从输入 Prompt（如正在修改的 500 行代码文件、RAG 检索出的合同原文）中匹配 N-Gram 子串作为草稿！在代码编辑与文档摘录场景接受率高达 **$\alpha = 0.84$（单步吐出 `2.98` 个词，快 `2.65×`）**；
   - **② `DeepSeek 原生 MTP (Multi-Token Prediction)`（`14B` 轻量预测头，训练期原生对齐）**：直接复用主模型最后一层隐状态预测未来词，接受率 **$\alpha = 0.81$（单步 `2.75` 个词）**；
   - **③ `EAGLE-3`（仅 `0.4B~1B` 特征级自回归头，适配任意 Llama/Qwen Dense 模型）**：拼接主模型多层特征向量做树状投机验证，接受率 **$\alpha = 0.78$（单步 `2.62` 个词）**。
2. **被低估的显存红利：吐字提速 `2.45×`（`14.2 ms ➔ 5.8 ms`）会让 Little's Law 在途并发槽位直接缩减 `-59.1%`！**
   - 当单步耗时从 `14.2 ms` 降至 **`5.8 ms`**（单用户流式速率跃升至 **`172.4 tok/s`**），每个请求占住 GPU 的端到端时间 $\text{E2EL}$ 缩短 **`2.45×`**；
   - 根据 Little's Law ($B_{\text{active}} = \text{QPS} \times \text{E2EL}$)，内存中同时挂着的活跃会话数从 `3,280` 路骤降至 **`1,340` 路（`-59.1%`）**，在 `450 QPS` 下将集群从 `64× H200 ($4.61M)` 压至 **`28× H200 ($2.02M，3 年净省 $2.59M / -56.2%)`**！

| 投机解码方案 | 额外权重显存开销 | 单步草稿长度 $K$ 与接受率 $\alpha$ | 每步期望生成词数 $\mathbb{E}[\tau]$ | 单流 `TPOT`（吐字速率） | 最优适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **⛔ 标准逐词自回归 (Baseline AR)** | `0 GB` | $K=0$ | `1.00 tok/step` | `14.2 ms` (`70.4 tok/s`) | 仅限 `Batch > 48` 算力已打满的高密批处理 |
| **⚠️ 第一代独立 `7B Draft + 70B Target`** | `+14 GB` + 独立 KV | $K=4, \alpha=0.68$ | `2.38 tok/step` | `8.6 ms` (`116 tok/s`) | **已淘汰**（双模型异构 TP 调度与独立 KV 管理复杂） |
| **✅ 方案 A：`Prompt Lookup (PLD N-Gram)`** | **`0.0 GB`（纯字符串匹配）** | **$K=4, \alpha=0.84$** | **`2.98 tok/step`** | **`5.3 ms` (`188.7 tok/s`)** | **代码局部重写 (`Fast-Apply`)、RAG 原文引用、JSON 字段复制** |
| **✅ 方案 B：`DeepSeek 原生 MTP`** | `+14 GB`（671B 的 `2%`） | **$K=3, \alpha=0.81$** | **`2.75 tok/step`** | **`5.8 ms` (`172.4 tok/s`)** | **`DeepSeek-V3/R1` 深度推理 `<think>` 与数学代码生成** |
| **✅ 方案 C：`EAGLE-3` 特征级草稿头** | **`+0.8~1.5 GB`**（无独立底层 KV） | **$K=4, \alpha=0.78$** | **`2.62 tok/step`** | **`6.1 ms` (`163.9 tok/s`)** | **`Llama-3.3 / Qwen3` 通用对话、客服与多轮 Agent** |

---

## 💬 二、架构师灵魂拷问与步步手算（Soul-Searching Q&A & Step-by-Step Math）

### Q1：给定草稿步数 $K$ 和单步平均接受概率 $\alpha$，怎么手算每步期望生成词数 $\mathbb{E}[\tau]$ 和端到端加速比 $S$？

1. **期望生成词数几何级数公式**：
   - 假设草稿器一次猜出 $K$ 个候选词，每个候选词被主模型验证通过的条件概率为 $\alpha \in [0, 1]$。即便第 1 个草稿词就被拒绝，主模型自身的前向传播也会保底修正并吐出 `1` 个正确词！因此每步总吐词数 $\tau \in \{1, 2, \dots, K+1\}$ 的数学期望为：
     $$\mathbb{E}[\tau] = \sum_{i=0}^{K} \alpha^i = \frac{1 - \alpha^{K+1}}{1 - \alpha}$$
   - **手算算例（当 $K = 3$, $\alpha = 0.81$ 时）**：
     $$\mathbb{E}[\tau] = 1 + 0.81 + 0.81^2 + 0.81^3 = 1 + 0.81 + 0.6561 + 0.5314 = \mathbf{2.9975\text{ tok/step}}$$
2. **计入草稿与验证算力开销比 $c_{\text{verify}}$ 后的净加速比公式**：
   $$S(\alpha, K, B) = \frac{\mathbb{E}[\tau]}{1 + T_{\text{draft}} / T_{\text{target}} + \Delta_{\text{verify}}(B, K)}$$
   - 当并发较低（$B \le 36$）时，主模型验证 $K+1=4$ 个词耗时仅比算 `1` 个词增加 `~18%`（分母 $\approx 1.22$），因此净加速比 $S = 2.98 / 1.22 = \mathbf{2.44\times}$，单词 `TPOT` 从 `14.2 ms` 直降至 **`5.8 ms`**！

---

## 🏗️ 三、按任务类型智能路由三大投机解码器的生产架构（Reference Architecture）

```mermaid
flowchart TB
    Req["企业交互请求 (450 QPS)"] --> Gate{"1. 检查当前实例活跃并发 Batch B?"}

    Gate -->|"B > 48 (算力已达 Roofline 屋顶!)"| Off["自动熔断关闭投机解码 · 回退标准自回归保最高吞吐"]
    Gate -->|"B <= 48 (HBM 带宽受限 · 空闲算力充沛)"| Task{"2. 识别请求任务特征?"}

    Task -->|"代码修改 / 合同原文提取 (Prompt 重复度高)"| PLD["启用 0GB Prompt Lookup (PLD N-Gram)<br/>α = 0.84 ➔ 2.98 tok/step · TPOT = 5.3 ms"]
    Task -->|"DeepSeek-V3/R1 深度推理 <think>"| MTP["启用 DeepSeek 原生 MTP 头<br/>α = 0.81 ➔ 2.75 tok/step · TPOT = 5.8 ms"]
    Task -->|"通用 Llama/Qwen 多轮对话"| EAGLE["启用 EAGLE-3 特征级树状投机<br/>α = 0.78 ➔ 2.62 tok/step · TPOT = 6.1 ms"]

    PLD & MTP & EAGLE --> Result["Little's Law 在途并发从 3,280 压至 1,340 路 (-59.1%)<br/>集群从 64× H200 缩至 28× H200 (3 年净省 $2.59M)"]
```

---

## ✅ 四、生产落地核对清单（Pre-Production Checklist）

- [ ] **对代码补全/重构、文档总结与 JSON 提取场景优先开启 `0 GB` 显存的 `Prompt Lookup Decoding (ngram_prompt_lookup_max=4)`**，白拿 `2.5×+` 提速；
- [ ] **在 `DeepSeek-V3/R1` 部署中预留 `+14 GB` 显存加载原生 `MTP` 权重**，将漫长的 `<think>` 思考过程耗时直接砍半；
- [ ] **强制配置动态并发门禁（`speculative_max_running_requests = 36 ~ 48`）**，防止大 Batch 下验证 Token 撑爆算力屋顶。
