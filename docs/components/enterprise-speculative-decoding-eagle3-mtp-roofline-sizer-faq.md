# 企业投机解码（Speculative Decoding：`EAGLE-3 / 原生 MTP / 独立小模型 Draft / Prompt Lookup`）Roofline 拐点、并发退化边界与 `PD` 分离容量规划指南（`#678`）

> **Language / 语言**: **简体中文** | [English](./enterprise-speculative-decoding-eagle3-mtp-roofline-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/speculative-decoding-eagle3-mtp-roofline-sizer-lab.html) · [🧮 交互式容量计算器（Sizer）](../reports/enterprise-speculative-decoding-eagle3-mtp-roofline-sizer.html) · [🃏 7-Card 4:5 视觉评测报告](../reports/enterprise-speculative-decoding-eagle3-mtp-roofline-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_speculative_decoding_eagle3_mtp_roofline_sizer/run.py) · [返回总目录](../full-catalog-zh.md)

![投机解码 EAGLE-3 与 MTP Roofline 架构总览](../../assets/svg/enterprise-speculative-decoding-eagle3-mtp-roofline-faq-summary.svg)

---

## 📌 3 分钟核心结论卡片（Executive Summary for Solution Architects）

在企业实时代码补全（IDE Copilot）、交互式 Agent 工具调用、实时语音助手与长思维链（`DeepSeek-V3/R1`、`Llama-3.3-70B`）推理场景中，业务方往往要求 **`P99 TPOT <= 10.0 ms`（单用户生成速率 `>= 100 tokens/s`）**。解决方案架构师（SA）在开启 **投机解码（Speculative Decoding）** 时最常遭遇两大生产事故：**① 不分并发盲目开启独立 `8B` Draft 模型（静态 $\gamma=5$），结果高峰期（`Batch Size B = 48`）集群总吞吐反降 `32%`、`P99 TPOT` 恶化至 `15.8 ms`；② 为压低 `TPOT` 强行把 `70B` 切到 `TP=8` 小 Batch 运行，导致集群膨胀至 `128× H200`（`$213.0万/年`），算力利用率（MFU）仅 `6.4%`**。基于第一性原理 Roofline 模型与 `160 QPS`（`4,096` 输入 / `512` 输出 Token）实测对标，本指南给出四条量化铁律：

1. **为什么标准自回归 `TP=2` 永远跨不过 `10.0 ms` TPOT 物理铁底？**
   - `Llama-3.3-70B-Instruct-FP8` 权重共 `70.6 GB`，在 `TP=2`（`2× H200 SXM`，可持续有效 HBM 带宽 `3.74 TB/s`）下每卡分片 **`35.30 GB`**。即便并发 `B = 1`，**纯读取一次权重就需 $35.30\text{ GB} / 3,740\text{ GB/s} = \mathbf{9.44\text{ ms}}$**！
   - 在生产常态并发 `B = 32` 下，加上 KV Cache 读取（`3.15 ms`）、`80` 层 `NVLink AllReduce`（`2.88 ms`）与调度尾开销（`2.73 ms`），单步 Decode 耗时达 **`18.20 ms`（仅 `54.9 tok/s/user`）**。若不借助投机解码打破“每步只产 `1` 个 Token”的束缚，只能强行扩至 **`TP=8`（Arch A，`9.4 ms` TPOT）**，消耗 **`128× H200`（`$2,130,176/年`）**。
2. **投机解码加速比黄金公式与期望接受长度 $\Omega(\alpha, \gamma)$**：
   - 设单步草稿长度（Speculative Depth）为 $\gamma$，单 Token 平均接受率为 $\alpha$，则每轮目标模型前向验证（Target Verification Pass）平均产出的合法 Token 数为：
     $$\Omega(\alpha, \gamma) = \sum_{i=0}^{\gamma} \alpha^i = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$$
   - 等效 `TPOT` 为：
     $$\text{TPOT}_{\text{spec}}(B, \gamma) = \frac{T_{\text{verify}}\big(B \cdot (\gamma + 1)\big) + \gamma \cdot T_{\text{draft}}(B)}{\Omega(\alpha, \gamma)}$$
   - 当采用 **单层 `EAGLE-3` / 原生 `MTP`（Multi-Token Prediction）特征头**（仅 `1.1B` 参数 = `TP=2` 每卡 `0.55 GB`，单步草稿仅 **`0.52 ms`**）且 $\alpha = 0.81, \gamma = 4$ 时，$\Omega(0.81, 4) = \mathbf{3.43\text{ tokens/step}}$；在 `B = 16` 下单轮验证耗时 `16.8 ms` + 草稿 `2.08 ms` = `18.88 ms`，均摊至 `3.43` 个 Token 后 **P50 TPOT 仅 `5.5 ms`、P99 TPOT 仅 `6.8 ms`（`147.1 tok/s/user`，比标准 `TP=2` 快 `2.68×`）**！
3. **高并发崩溃机理与 Roofline 临界 Batch 公式 $B_{\text{crit}}(\gamma)$**：
   - 投机解码的本质是**“拿空闲的 Tensor Core 算力换取 HBM 权重读取次数减少”**。在 `H200 FP8`（中小矩阵有效算力 `1,150 TFLOPS`，有效带宽 `3.74 TB/s`）上，算术强度拐点（Ridge Point）为：
     $$I_{\text{ridge}} = \frac{1,150\text{ TFLOPS}}{3.74\text{ TB/s}} = \mathbf{307.5\text{ tokens/pass}}$$
   - 当验证 Token 总数 $N_{\text{verify}} = B \times (\gamma + 1)$ 逼近或超过 $I_{\text{ridge}}$ 时，目标模型验证从 **访存受限（Memory-Bound）蜕变为计算受限（Compute-Bound）**，此时每步被拒绝的 $(\gamma + 1 - \Omega)$ 个 Token 直接浪费海量算力！
   - 对独立 `8B` Draft 模型（Arch B，静态 $\gamma=5$，单步草稿 `2.14 ms × 5 = 10.7 ms`），**当并发 $B > 18$ 时净吞吐即跌破无投机基线**；在 `B = 48`（$N_{\text{verify}} = 288$）下浪费 `51.2%` 验证 FLOPs，`P99 TPOT` 恶化至 **`15.8 ms`**。
4. **生产最优架构（Arch D：`PD 分离 TP=2` + `1-Layer EAGLE-3 / 原生 MTP` + 动态批大小感知控制器 $\gamma(B)$）**：
   - 通过 **PD 分离**（`4× TP=2 = 8 卡` Prefill 隔离长上下文首包洪峰 + `14× TP=2 = 28 卡` Decode 维持低并发 $B \le 16$），并配置 **动态投机步长控制器 $\gamma(B)$**（$B \le 16 \to \gamma=4$；$16 < B \le 32 \to \gamma=2$；$32 < B \le 36 \to \gamma=1$；$B > 36 \to \gamma=0$ 自动旁路），仅需 **`36× H200`（`$599,112/年`）** 即可实现 **`P99 TPOT = 6.8 ms`、`P99 TTFT = 195 ms`、`99.6%` SLA Goodput**，比 `TP=8` 暴力扩卡方案 **节省 `92` 张 H200（`-71.88%` 卡数，年省 `$153.1万`）**！

---

## 🔍 灵魂拷问 Q&A（Solution Architect Deep-Dive）

### Q1：为什么同样是投机解码，“独立小模型 Draft（`70B + 8B`）”在生产环境迅速被“`EAGLE-3` / 原生 `MTP`（Multi-Token Prediction）”和“Prompt Lookup”取代？

作为架构师，选型投机解码方案必须同时评估 **草稿开销比 $c_{\text{draft}} = T_{\text{draft}} / T_{\text{target}}$**、**接受率 $\alpha$** 与 **KV Cache 运维复杂度** 三大指标：

| 技术维度 | 方案 1：独立 Draft 模型 (`Llama-3.1-8B` + `70B`) | 方案 2：Prompt Lookup / N-Gram 前缀匹配 | 方案 3：`EAGLE-3` / 原生 `MTP` 特征头（强烈推荐） |
| :--- | :--- | :--- | :--- |
| **核心机理** | 独立运行完整 `32` 层 `8B` 小模型自回归生成 $\gamma$ 个候选 Token | 在输入 Prompt 与历史输出中用后缀树/N-Gram 零参数匹配后续片段 | 复用目标模型倒数第二层 Hidden States，仅过 **1 层轻量 Transformer 头** 预测后续 Token（或树状候选） |
| **额外权重显存 (`TP=2`)** | **`4.0 GB/GPU`**（外加独立 8B 的 `32` 层 KV Cache！） | **`0.0 GB`**（纯 CPU/GPU 字典索引） | **`0.55 GB/GPU`**（`1.1B FP8` 切分至 `TP=2`，共享主模型底座） |
| **单步草稿耗时 $T_{\text{draft}}$** | **`2.14 ms/step`**（$\gamma=5$ 串行耗时 **`10.70 ms`**！） | **`0.15 ms/step`**（$\gamma=4$ 仅 **`0.60 ms`**） | **`0.52 ms/step`**（仅 1 层 LayerNorm + Attention + MLP，$\gamma=4$ 共 **`2.08 ms`**） |
| **通用+代码混合接受率 $\alpha$** | `0.695`（小模型与大模型分布偏差明显） | `0.540`（代码编辑/RAG 摘录高达 `0.72`，但自由问答仅 `0.34`） | **`0.810`**（直接输入主模型高维特征向量，分布对齐度极高） |
| **期望每轮产出 $\Omega(\alpha, \gamma)$** | `2.91 tokens/step` ($\gamma=5$) | `2.07 tokens/step` ($\gamma=4$) | **`3.43 tokens/step`** ($\gamma=4$) |
| **工程与调度痛点** | 需同时管理两套 PagedAttention 物理块表与两套 TP 通信域 | 零显存开销，但对非重复性推理/数学/创意写作几乎无效 | `vLLM v1` / `SGLang` 原生融合单卡内核，支持 `DeepSeek-V3/R1` 原生 `MTP` 与 `Llama/Qwen` `EAGLE-3` |

---

### Q2：如何手算给定 Batch Size $B$ 下的投机解码真实 TPOT，以及为什么高并发下开启投机解码反而变慢？

让我们对 `Llama-3.3-70B-FP8`（`TP=2` on `H200`）在不同并发 $B \in \{4, 16, 32, 48, 64\}$ 下的单步耗时与有效 `TPOT` 做精确手算拆解：

1. **目标模型验证步耗时模型 $T_{\text{verify}}(N_{\text{verify}})$**（其中 $N_{\text{verify}} = B \cdot (\gamma + 1)$）：
   $$T_{\text{verify}}(B, \gamma) = \max\left(T_{\text{HBM\_weights}}, \; \frac{2 \cdot P_{\text{shard}} \cdot B \cdot (\gamma + 1)}{\text{TFLOPS}_{\text{eff}}}\right) + T_{\text{KV\_attn}}(B, L_{\text{ctx}}, \gamma) + T_{\text{AllReduce}} + T_{\text{tail}}$$
   - 当 $N_{\text{verify}} \le 120$（例如 $B=16, \gamma=4 \implies N_{\text{verify}} = 80$）：GEMM 仍由 HBM 权重读取主导，验证 80 个 Token（`16.8 ms`）仅比验证 16 个 Token（`16.6 ms`）多出 **`0.2 ms`**！
   - 当 $N_{\text{verify}} \ge 240$（例如 $B=48, \gamma=5 \implies N_{\text{verify}} = 288$）：GEMM 逼近/跨过 `307.5 tokens` 算力拐点，验证步耗时飙升至 **`24.9 ms`**，再叠加 `8B` 草稿串行 `10.7 ms`，总步长高达 **`35.6 ms`**！

2. **不同 Batch Size 下的实测/手算对比表（`results.json` 封印数据）**：

| 并发 Batch Size ($B$) | 验证 Token 数 ($N_{\text{verify}}, \gamma=4$) | 标准自回归 `TP=2` TPOT | 独立 `8B` Draft (静态 $\gamma=5$) TPOT | Prompt Lookup ($\gamma=4$) TPOT | `EAGLE-3 / MTP` + 动态 $\gamma(B)$ TPOT | 动态控制器激活 $\gamma(B)$ | 相对标准 `TP=2` 加速比 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B = 4`** | `20 tokens` | `15.4 ms` | `9.2 ms` | `8.1 ms` | **`4.9 ms` (`204 tok/s`)** | **`γ = 4`** | **`3.14×`** |
| **`B = 16`** | `80 tokens` | `16.6 ms` | `11.4 ms` | `9.6 ms` | **`6.8 ms` (`147 tok/s`)** | **`γ = 4`** | **`2.44×`** |
| **`B = 32`** | `160 tokens` | `18.2 ms` | `13.9 ms` | `11.2 ms` | **`8.4 ms` (`119 tok/s`)** | **`γ = 2`** | **`2.17×`** |
| **`B = 48`** | `240 tokens` | `20.5 ms` | `15.8 ms` | `13.4 ms` | **`9.6 ms` (`104 tok/s`)** | **`γ = 1`** | **`2.14×`** |
| **`B = 64`** | `320 tokens` (> $I_{\text{ridge}}$) | `23.4 ms` | **`26.8 ms` (反慢劣化!)** | `18.9 ms` | **`11.8 ms` (PD 分离限流 $B \le 16$)** | **`γ = 0` (自动旁路)** | **`1.98×` (含 PD 隔离)** |

---

### Q3：为什么在生产环境中，“投机解码（`EAGLE-3 / MTP`）”必须与“PD 分离（Prefill-Decode Disaggregation）”配对部署？

如果采用 **Prefill-Decode 混部（Colocated Continuous Batching + Chunked Prefill）**：
- 每当一条 `4,096` Token 的新请求插入正在运行 `EAGLE-3` 的 Decode 实例时，哪怕开启 `Chunked Prefill`（例如 `512` Token/chunk），该实例当步的 GEMM Token 总数立即变成 $N_{\text{step}} = 512 + 16 \times 5 = \mathbf{592\text{ tokens}} \gg I_{\text{ridge}} (307.5)$！
- 这意味着：**只要有 Prefill 块混入，当步的算力余量（Idle FLOPs）瞬间归零**，投机解码不仅失去免費捎带验证的红利，反而把单步耗时撑大 `25–40 ms`，直接打穿 `P99 TPOT <= 10.0 ms` 的严苛红线！
- **PD 分离 + EAGLE-3/MTP 黄金组合（Arch D）**：
  - **Prefill 池（`4 × TP=2 = 8× H200`）**：专职吞吐计算密集的 `4,096` 输入首包，关闭投机解码，满载 Tensor Core 算力，`P99 TTFT = 195 ms`；
  - **Decode 池（`14 × TP=2 = 28× H200`）**：通过 `GPUDirect RDMA` 接收首包 KV Cache，永远只跑纯 Decode 步，将单副本并发严格控制在 $B \in [8, 16]$ 的黄金访存受限区，让 `EAGLE-3 / MTP` ($\gamma=4, \Omega=3.43$) 持续稳定跑出 **`6.8 ms` P99 TPOT**！

---

## 📊 四大生产架构端到端选型决策矩阵（`160 QPS`，`Llama-3.3-70B-FP8`，SLA：`P99 TPOT <= 10.0 ms`）

| 评估维度 | Arch A：标准自回归 `TP=8` 暴力扩卡 | Arch B：独立 `8B` Draft（静态 $\gamma=5$） | Arch C：Prompt Lookup / N-Gram ($\gamma=4$) | **Arch D：`PD 分离 TP=2` + `EAGLE-3/MTP` 动态 $\gamma(B)$（推荐）** |
| :--- | :---: | :---: | :---: | :---: |
| **并行与池化形态** | 混部 `TP=8`（16 副本） | 混部 `TP=2`（32 副本） | 混部 `TP=2`（24 副本） | **PD 分离：`4× TP=2` Prefill + `14× TP=2` Decode** |
| **草稿头机制与显存开销** | 无 (`1.00 tok/step`) | 独立 `8B-FP8` (`4.0 GB/GPU`) | 后缀树匹配 (`0.0 GB`) | **单层 `1.1B EAGLE-3/MTP` (`0.55 GB/GPU`)** |
| **平均单 Token 接受率 $\alpha$** | N/A | `69.5%` | `54.0%` | **`81.0%`** |
| **每步期望产出 $\Omega(\alpha,\gamma)$** | `1.00 tok/step` | `2.91 tok/step` | `2.07 tok/step` | **`3.43 tok/step` ($\gamma=4$)** |
| **单轮草稿 + 验证耗时** | `0.0 + 9.4 = 9.4 ms` | `10.7 + 24.9 = 35.6 ms` | `0.6 + 19.2 = 19.8 ms` | **`2.08 + 16.8 = 18.88 ms`** |
| **P50 / P99 TPOT** | `7.8 ms` / `9.4 ms` | `12.1 ms` / **`15.8 ms` ❌** | `9.1 ms` / **`10.8 ms` ⚠️** | **`5.5 ms` / `6.8 ms` ✅（快 `2.68×`）** |
| **单用户体验速率 (`tok/s/user`)** | `106.4 tok/s` | `63.3 tok/s` | `92.6 tok/s` | **`147.1 tok/s`** |
| **P99 TTFT (`4,096` 输入)** | `240.0 ms` | `485.0 ms` ❌ | `340.0 ms` | **`195.0 ms` ✅** |
| **无效验证 FLOPs 浪费率** | `0.0%`（但 MFU 仅 `6.4%`） | `51.2%` | `58.4%` | **`24.6%`（动态受控）** |
| **SLA 达标有效吞吐率 (Goodput)** | `99.1%` | `61.4%` | `86.2%` | **`99.6%`** |
| **所需 `H200 (141GB)` 总卡数** | `128 张` | `64 张` | `48 张` | **`36 张`（`8 P + 28 D`，省卡 `71.88%`）** |
| **年度总拥有成本 (Annual TCO)** | `$2,130,176 / 年` | `$1,065,088 / 年` | `$798,816 / 年` | **`$599,112 / 年`（年省 `$153.1万`）** |

---

## ✅ 生产落地核对清单（Pre-Production Solution Architect Checklist）

- [ ] **禁止在高并发混部实例上固定死静态 $\gamma \ge 5$**：务必配置随活跃 Batch Size $B$ 自动阶梯退避的投机步长策略（如 `vLLM` `--speculative-disable-by-batch-size 36` 或 `SGLang` 动态 `EAGLE` 步长控制），防止突发流量打爆算力拐点 $I_{\text{ridge}}$。
- [ ] **优先选用特征层单层头（`EAGLE-3` 或模型原生 `MTP` 如 `DeepSeek-V3/R1`、`MiMo`、`Qwen`）**：摒弃维护双模型权重与双份 KV Cache 的独立 `7B/8B` Draft 架构，将草稿步开销比 $c_{\text{draft}}$ 严格压制在 `< 0.12` 以内。
- [ ] **高相似代码编辑/文档改写场景叠加 `Prompt Lookup / PLD` 混合回退**：对 `git diff` 重写、RAG 原文引用等输入输出重合度 `> 70%` 的路由分支，可零显存启用 N-Gram Lookup 作为零成本一级草稿。
- [ ] **严苛 `< 10 ms` TPOT 场景强制启用 PD 分离**：确保 Decode 池不被新到达请求的 Chunked Prefill 抢占 Tensor Core 算力，维持 Decode 单实例并发 $B \le 16$。
- [ ] **核心监控指标大盘（Prometheus / Grafana）**：持续采集 `spec_decode_draft_acceptance_rate` ($\alpha$)、`spec_decode_mean_accepted_length` ($\Omega$)、`spec_decode_draft_latency_ms` 与 `spec_decode_wasted_tokens_total`；当线上平均 $\alpha < 0.55$ 或 $\Omega < 1.8$ 时触发告警或自动降级 $\gamma$。
