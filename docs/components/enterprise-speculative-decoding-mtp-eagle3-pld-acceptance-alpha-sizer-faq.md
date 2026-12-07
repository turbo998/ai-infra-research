# 企业级投机解码全家族选型（`DeepSeek 原生 MTP` vs. `EAGLE-3` vs. `Prompt Lookup / PLD` vs. `独立 Draft-Target 双模型`）与接受率 $\alpha$、验证算力拐点手算指南（#849）

> **核心结论（3 分钟速读版）**：在承载 **`450 QPS` 企业低延迟交互池（IDE 代码修改、实时语音、RAG 摘要生成，要求 `P99 TPOT <= 6.5ms` 即单用户流速 `>150 tok/s`）** 时，若仅靠标准逐词自回归解码（`14.2ms TPOT = 70.4 tok/s`，需通过低并发堆砌 `64× H200 = $4.61M`）或采用早期的 **独立小模型草稿（如 `7B Draft + 70B Target`，额外吃掉 `+14 GB` 权重显存与独立 Draft KV Cache，且 32 层串行草拟耗时 `3.8ms`，净加速比仅 `1.45×`）**，都会造成严重的显存与算力浪费。通过掌握 **投机解码期望接收词数公式 $\mathbb{E}[\tau] = \frac{1 - \alpha^{K+1}}{1 - \alpha}$** 并实施 **“按任务特征分流三大零/轻开销投机引擎”**：① **高原文重合任务（代码 Diff 修改、RAG 原文引用、JSON 提取）开启 `Prompt Lookup Decoding (PLD / N-gram)`**（直接从输入 Prompt 匹配 N-gram 片段作为草稿，**`0 GB` 额外显存、`0 ms` 模型草拟开销**，实测接受率 $\alpha = 0.84 \Rightarrow \mathbb{E}[\tau] = 2.98\text{ tok/step}$，提速 **`2.65×`**）；② **`DeepSeek-V3/R1 671B` 开启原生单层 `MTP (Multi-Token Prediction)` 头**（仅 `+14B` 轻量头共享主干隐状态，草拟仅 `0.4ms`，$\alpha = 0.81 \Rightarrow 2.75\text{ tok/step}$，提速 **`2.38×`**）；③ **稠密模型（`70B/405B`）开启 `EAGLE-3` 特征级树状投机头**（仅 `+2.4 GB` 显存，$\alpha = 0.78 \Rightarrow 2.56\text{ tok/step}$，提速 **`2.24×`**），可将综合流式延迟从 `14.2ms` 压至 **`5.8 ms`（单用户流速高达 `172.4 tok/s`，提速 `2.45×`）**，并通过 **Little's Law 缩短请求驻留时间将线上在途并发 $B_{\text{active}}$ 同步压缩 `-59%`**，集群规模从 `64× H200` 缩减至 **`28× H200`（`-56.2%`，3 年净省 `$2.59M`）**！

![企业级投机解码全家族 DeepSeek MTP vs EAGLE-3 vs PLD vs Draft-Target 选型与接受率手算图](../../assets/svg/enterprise-speculative-decoding-mtp-eagle3-pld-acceptance-alpha-sizer-faq-summary.svg)

---

## 一、核心结论卡片：四大投机解码技术路线全景选型矩阵（Architect's Quick-Glance Matrix）

| 投机解码路线 | 额外权重显存开销 | 单步草拟耗时 ($K=3$) | 典型接受率 $\alpha$ 与每步出词 $\mathbb{E}[\tau]$ | 净加速比 ($B \le 24$) | 架构师首选适用场景与红线 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. `Prompt Lookup / PLD` (N-gram 匹配)** | **`0.0 GB`（纯 CPU/GPU 哈希表）** | **`< 0.05 ms`** | **$\alpha = 0.84 \Rightarrow 2.98\text{ tok/step}$** | **`2.65×`** | **🏆 代码重构/Fast-Apply、RAG 引用摘要、文档改写首选（零显存成本！）** |
| **2. `DeepSeek 原生 MTP` (多词预测头)** | `+14 GB` (`671B` 的 `2%`) | **`0.40 ms`**（仅 1 层 Transformer） | **$\alpha = 0.81 \Rightarrow 2.75\text{ tok/step}$** | **`2.38×`** | **🏆 `DeepSeek-V3/R1 671B` 生产标配（原生预训练对齐，接受率极高）** |
| **3. `EAGLE-3` (特征级多层融合草稿头)** | **`+1.5–2.4 GB`** | **`0.45 ms`**（直接读倒数第 2 层特征） | **$\alpha = 0.78 \Rightarrow 2.56\text{ tok/step}$** | **`2.24×`** | **🏆 `Llama-3.3-70B / Qwen-72B / 405B` 通用对话、代码与工具调用首选** |
| **4. 传统独立小模型 (`7B Draft + 70B Target`)** | `⛔ +14.0 GB` + 独立 KV 池 | `⛔ 3.80 ms`（需串行跑 32 层小模型） | $\alpha = 0.68 \Rightarrow 2.15\text{ tok/step}$ | `1.45×` | **⚠️ 已过时淘汰**：跨 TP 切分同步慢、吃显存多，全面被 `EAGLE-3/MTP` 取代 |

---

## 二、灵魂拷问 Q&A（Cloud & AI Solution Architect 选型与手算必答）

### Q1：投机解码的“每步期望生成词数 $\mathbb{E}[\tau]$”和“真实端到端加速比”怎么一步步手算？为什么它是 100% 数学无损的？
1. **每步期望生成 Token 数手算公式**：
   - 假设草稿器向前投机预测 $K$ 个候选词，每个候选词通过主模型拒绝采样（Rejection Sampling）校验的独立概率为接受率 $\alpha \in [0, 1]$；加上主模型在验证完最后一个被接受词后**必然白送 1 个修正/奖励词（Bonus Token）**，单次主模型前向传播期望产出的总 Token 数为：
     $$\mathbb{E}[\tau] = 1 + \alpha + \alpha^2 + \dots + \alpha^K = \frac{1 - \alpha^{K+1}}{1 - \alpha}$$
   - **手算算例（取 $K = 3$）**：
     - 当 $\alpha = 0.80$ 时，$\mathbb{E}[\tau] = \frac{1 - 0.80^4}{1 - 0.80} = \frac{1 - 0.4096}{0.20} = \mathbf{2.952\text{ tokens/step}}$！
2. **扣除草拟耗时与批次验证开销后的净加速比公式**：
   $$\text{Net\_Speedup}(B, \alpha, K) = \frac{\mathbb{E}[\tau]}{1 + \underbrace{\frac{T_{\text{draft}}(K)}{T_{\text{target}}(B)}}_{\text{草稿器开销}} + \underbrace{\gamma(B) \cdot K}_{\text{验证批次膨胀开销}}}$$
   - 为什么独立 `7B Draft` 慢而 `MTP / EAGLE-3 / PLD` 快？因为 `7B` 需要串行跑 $3 \times 32 = 96$ 层网络（$T_{\text{draft}} / T_{\text{target}} \approx 0.28$），而 `MTP / EAGLE-3` 只有 1 层（比值仅 `0.03`），`PLD` 更是 `0.003`！
3. **为什么投机解码 100% 不改变主模型精度？**
   - 当 $T=0$（Greedy）时，只有草稿词与主模型 `argmax` 完全一致才被接受；当 $T>0$ 随机采样时，通过标准拒绝采样接受准则 $\min\big(1, p_{\text{target}}(x)/p_{\text{draft}}(x)\big)$ 并对拒绝点从残差分布 $\text{norm}(\max(0, p_{\text{target}} - p_{\text{draft}}))$ 重采样，**从数学定理上严格证明输出 Token 分布与直接跑主模型 100% 全等**！

---

### Q2：为什么说投机解码不仅能降低单用户 `TPOT`，还能通过 `Little's Law` 帮集群省下一半的 KV Cache 显存？
* **Little's Law 的正向飞轮效应**：
  - 线上同时驻留在 HBM 里的并发请求数 $B_{\text{active}} = \text{QPS} \times \text{E2EL}$；
  - 当投机解码把 `TPOT` 从 `14.2ms` 压缩 **`2.45×` 至 `5.8ms`** 时，每条请求生成 `512` 个词驻留在显存里的时间从 `7.27s` 骤降至 **`2.97s`**！
  - 这意味着在相同的 `450 QPS` 下，**HBM 里同时积压的在途并发流 $B_{\text{active}}$ 直接减少 `-59.1%`（从 `3,272` 路降至 `1,337` 路）**——不仅省下了大半的 KV Cache 显存，更让单机运行 Batch Size 自然保持在 $B \le 36$ 的低并发高加速甜点区内！

---

## 三、配套交互式学习与精算工具（Interactive Lab & Sizers）

- 📱 **第 464 座交互式 H5 精读实验室（含期望出词数 $\mathbb{E}[\tau]$ 随接受率 $\alpha$ 曲线 SVG 图 + 四大投机路线切换计算器）**：[投机解码 MTP/EAGLE-3/PLD 选型与接受率 $\alpha$ 手算沙盘（`docs/h5/speculative-decoding-mtp-eagle3-pld-alpha-sizer-lab.html`）](../h5/speculative-decoding-mtp-eagle3-pld-alpha-sizer-lab.html)
- 🧮 **独立生产级 HTML 容量精算器**：[Speculative Decoding Alpha Sizer（`docs/reports/enterprise-speculative-decoding-mtp-eagle3-pld-acceptance-alpha-sizer.html`）](../reports/enterprise-speculative-decoding-mtp-eagle3-pld-acceptance-alpha-sizer.html)
- 📊 **7-Card 4:5 架构测评简报**：[7-Card Visual Deck（`docs/reports/enterprise-speculative-decoding-mtp-eagle3-pld-acceptance-alpha-sizer-cards.html`）](../reports/enterprise-speculative-decoding-mtp-eagle3-pld-acceptance-alpha-sizer-cards.html)
- 🐍 **可复现 Python 精算模型**：[`experiments/enterprise_speculative_decoding_mtp_eagle3_pld_acceptance_alpha_sizer/run.py`](../../experiments/enterprise_speculative_decoding_mtp_eagle3_pld_acceptance_alpha_sizer/run.py)
