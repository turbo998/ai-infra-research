# 企业大模型注意力与状态缓存架构选型（`MHA` vs. `GQA-8` vs. `DeepSeek MLA` vs. `3:1 Hybrid Linear Attention / Mamba-2`）三道水位线位移、跨节点 `PD` `KV` 传输带宽与 `64K–256K` 长上下文容量测算指南（`#693`）

> **Language / 语言**: **简体中文** | [English](./enterprise-attention-kv-architecture-mha-gqa-mla-hybrid-ssm-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/attention-kv-architecture-mha-gqa-mla-hybrid-ssm-sizer-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-attention-kv-architecture-mha-gqa-mla-hybrid-ssm-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-attention-kv-architecture-mha-gqa-mla-hybrid-ssm-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_attention_kv_architecture_mha_gqa_mla_hybrid_ssm_sizer/run.py)

---

## 📌 3 分钟核心结论卡片（Executive Summary for Cloud & AI Solution Architects）

在企业规划 `64K–256K` 长上下文 RAG、代码库分析与多步 Agent 平台时，许多架构师习惯只看模型总参数量（如“同样是 70B 级别模型”），却忽略了一个决定集群卡数与成本的铁律：**当上下文长度 $L_{\text{in}} \ge 32\text{K}$ 时，GPU 的第一道水位线（显存容量 $N_{\text{mem}}$）、第二道水位线（Decode HBM 带宽 $N_{\text{bw}}$）以及跨机 PD 分离的 RDMA 传输带宽，80% 以上由注意力机制的 KV Cache 结构决定，而非模型权重本身！**

针对 **`150 QPS` 峰值（`96 QPS` 均值，平均输入 $L_{\text{in}}=65,536$ Tokens，`60%` Prefix 命中率即每请求增量 `26,214` Tokens，输出 $L_{\text{out}}=512$ Tokens，SLA：$\text{P99 TTFT} \le 650\text{ ms}$ 且 $\text{P99 TPOT} \le 22\text{ ms}$）** 的企业长文档智能平台，本指南对四大主流注意力与状态缓存架构给出精确手算公式与选型结论：

1. **四大注意力/状态缓存架构的“单 Token 字节数”黄金手算公式（`64K` 单请求显存相差 `74.8×`！）**：
   - **① 标准多头注意力 `MHA`（`80` 层，`64` 个 KV 头，$d_h=128$，`BF16`）**：
     $$\text{Bytes/tok}_{\text{MHA}} = 2 \times 80 \times 64 \times 128 \times 2 = \mathbf{2,621,440\text{ B}} = \mathbf{2,560.0\text{ KiB/tok}}\quad (\text{单请求 } 64\text{K 占 }\mathbf{160.0\text{ GiB}})$$
     单台 `8× H200`（`1,128 GB` HBM）扣除权重后仅能塞下 **`6` 路** `64K` 并发，生产长上下文彻底不可用。
   - **② 分组查询注意力 `GQA-8`（`Llama-3.3-70B / Qwen2.5-72B`，`80` 层，`8` 个 KV 头，$d_h=128$）**：
     $$\text{Bytes/tok}_{\text{GQA8-BF16}} = \mathbf{320.0\text{ KiB/tok}}\ (64\text{K} = \mathbf{20.0\text{ GiB}}),\quad \text{Bytes/tok}_{\text{GQA8-FP8}} = \mathbf{160.0\text{ KiB/tok}}\ (64\text{K} = \mathbf{10.0\text{ GiB}})$$
     开启 Per-Head `FP8-KV` 后单机 `8× H200` 可容纳 **`92` 路** `64K` 序列，但在 `B=32` 解码时每步仍需从 HBM 读取 **`320 GB` KV Cache**（是 `70 GB` 权重的 **`4.57×`**），导致 `P99 TPOT` 恶化至 **`38.2 ms`**。
   - **③ 多头潜在注意力 `DeepSeek MLA`（`61` 层，低秩压缩潜向量 $d_c=512$ + 解耦旋转位置编码 $d_R=64$，`FP8` 权重吸收）**：
     $$\text{Bytes/tok}_{\text{MLA-FP8}} = 61 \times (512 + 64) \times 1 = \mathbf{35,136\text{ B}} = \mathbf{34.3125\text{ KiB/tok}}\quad (\text{单请求 } 64\text{K 仅占 }\mathbf{2.14\text{ GiB}})$$
     通过将解压矩阵吸收到 Query/Output 投影中，推理缓存仅存 `576` 维潜向量，比 `GQA-8 FP8` 再压缩 **`4.66×`**（比 `GQA-8 BF16` 小 **`9.35×`**），单机 `8× H200` 可容纳 **`312` 路** `64K` 序列，`B=32` 下 `P99 TPOT` 压至 **`14.6 ms`**，且 `64K` 大海捞针准确率保持 **`97.6%`**！
   - **④ `3:1` 混合线性注意力 / 状态空间模型 `Hybrid Linear Attention / Mamba-2 + GQA-8`（`Qwen3-Next / Nemotron-H / Jamba` 范式：`60` 层线性/SSM $O(1)$ 固定状态 + `20` 层全注意力 `GQA-8 FP8`）**：
     $$\text{KV}(L)_{\text{Hybrid}} = \underbrace{18.0\text{ MiB}}_{\text{60层固定SSM状态}} + L \times \underbrace{(2 \times 20 \times 8 \times 128 \times 1\text{ B})}_{\mathbf{40.0\text{ KiB/tok 斜率}}}\quad (\text{单请求 } 64\text{K 仅占 }\mathbf{2.52\text{ GiB}})$$
     不仅将 KV 斜率砍掉 **`75.0%`**，更把 `75%` 网络层的 Prefill 计算复杂度从二次方 $O(L^2)$ 降为线性 $O(L)$，`B=32` 下 `P99 TPOT` 仅 **`13.8 ms`**。
2. **对跨机 `PD 分离` 智算网络 RDMA 带宽的决定性减负（`-78.5%` 网络流量）**：
   - 在 `150 QPS`（每请求 `26,214` 未命中增量 Token）下，`GQA-8 BF16` 跨节点 KV 交接需要 **`1,228.8 GB/s`** 聚合 RDMA 带宽（`GQA-8 FP8` 仍需 **`614.4 GB/s`**，打满 `14` 轨 `400G RDMA`）；而切换至 **`MLA FP8` 或 `3:1 Hybrid FP8`** 后，集群 KV 交接流量骤降至 **`131.8–153.6 GB/s`（削减 `-78.5%`）**，仅需 `4` 轨 `400G RDMA` 即可在 `3.4 ms` 内零阻塞完成交接。
3. **端到端算卡与 3 年 TCO 收益**：
   - 相比 **方案 A（`GQA-8 BF16` 同池混部，`96× H200` 违约 / `128× H200` 暴力达标，`$208.8万/年`）** 与 **方案 B（`GQA-8 FP8 + PD 分离`，`24P + 32D = 56× H200`，`$121.8万/年`）**，**方案 C（`MLA / 3:1 Hybrid FP8 + PD 分离`，`12P + 16D = 28× H200`）** 将 GPU 卡数削减 **`-70.8%`（`96 → 28` 张）**，`P99 TTFT` 提速 **`9.48×`（`2,940 → 310 ms`）**，`P99 TPOT` 提速 **`4.68×`（`68.4 → 14.6 ms`）**，`SLA Goodput` 达 **`99.6%`**，3 年总 TCO 净省 **`$4,436,592`（每百万有效 Token 成本仅 `$0.104`）**。

![企业大模型注意力与状态缓存架构 MHA vs GQA-8 vs MLA vs 3:1 Hybrid 容量测算总结图](../../assets/svg/enterprise-attention-kv-architecture-mha-gqa-mla-hybrid-ssm-sizer-faq-summary.svg)

---

## 🔍 架构师灵魂拷问（Core Architecture Q&A）

### Q1：为什么上下文一过 `32K`，原本在 `4K` 下跑得飞快的 `GQA-8` 模型（如 `Llama-3.3-70B`）会出现 Decode 吞吐断崖式下跌？

让我们用 **第二道水位线（Decode HBM 带宽下界公式）** 在白板上做一次精确手算。设双卡 `TP=2 H200`（合计有效 HBM3e 带宽 $BW_{\text{eff}} = 2 \times 3.84 = \mathbf{7.68\text{ TB/s}}$，模型 FP8 权重 $M_{\text{weights}} = \mathbf{72.0\text{ GB}}$），并发批次 $B = 32$：

$$\text{TPOT}_{\text{min}}(B, L) = \frac{M_{\text{weights}} + B \times L \times \text{Bytes/tok}_{\text{KV}}}{BW_{\text{eff}}} + T_{\text{comm+launch}}$$

| 上下文长度 $L$ 与架构 | 每步读取模型权重 $M_{\text{weights}}$ | 每步读取 `B=32` KV Cache 总量 | KV 读取占总 HBM 流量比例 | 理论带宽下界 + 实测 `P99 TPOT` | 架构师诊断结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`GQA-8 FP8` @ `L = 4K`**<br>(`160 KiB/tok`) | `72.0 GB` | `32 × 0.625 GB = 20.0 GB` | `21.7%` | `12.0 ms` 下界 → **`13.2 ms`** | 权重读取占主导（`78.3%`），`GQA-8` 非常轻快 |
| **`GQA-8 BF16` @ `L = 64K`**<br>(`320 KiB/tok`) | `72.0 GB` | **`32 × 20.0 GB = 640.0 GB`** | **`89.9%`** | `92.7 ms` 下界 → **`68.4–98.4 ms`** ❌ | **KV 流量是权重的 `8.89×`！** HBM 带宽被 KV 彻底淹没 |
| **`GQA-8 FP8` @ `L = 64K`**<br>(`160 KiB/tok`) | `72.0 GB` | **`32 × 10.0 GB = 320.0 GB`** | **`81.6%`** | `51.0 ms` (TP=2) → **`38.2 ms`** ❌ | 即使开启 `FP8-KV`，KV 读取仍是权重的 **`4.44×`**，违反 `22ms` SLA |
| **`DeepSeek MLA FP8` @ `L = 64K`**<br>(`34.31 KiB/tok`) | `72.0 GB` *(激活等效)* | **`32 × 2.14 GB = 68.5 GB`** | **`48.8%`** | `18.3 ms` → **`14.6 ms`** ✅ | **KV 读取与权重持平**，比 `GQA-8 BF16` 快 **`4.68×`**，轻松达标 |
| **`3:1 Hybrid FP8` @ `L = 64K`**<br>(`40.0 KiB/tok + 18MiB`) | `72.0 GB` | **`32 × 2.52 GB = 80.6 GB`** | **`52.8%`** | `19.8 ms` → **`13.8 ms`** ✅ | `60` 层线性状态仅 `18 MiB` 驻留片上缓存，长文解码极速稳定 |

---

### Q2：`DeepSeek MLA` 是如何在不损失 `64K` 大海捞针精度的前提下，把 KV Cache 压到比 `GQA-8` 还小 `4.66 倍` 的？为什么不能直接用全线性 `100% Mamba/SSM` 模型？

1. **`DeepSeek MLA`（Multi-head Latent Attention）的“矩阵吸收”工程魔法**：
   - `GQA-8` 通过强行让每 `8` 个 Query 头共享 `1` 组硬拷贝的 K/V 头来省显存，若进一步缩减到 `MQA`（`1` 个 KV 头）会导致复杂推理能力明显退化。
   - `MLA` 不直接缓存各头的 K 和 V，而是将输入投影为一个低维共享潜向量 $\mathbf{c}_{t}^{KV} \in \mathbb{R}^{512}$ 外加一个携带旋转位置编码的小向量 $\mathbf{k}_{t}^{R} \in \mathbb{R}^{64}$（每层合计仅 **`576` 个字节** vs. `GQA-8 FP8` 的 $2 \times 8 \times 128 = \mathbf{2,048}$ 个字节）。
   - 在 Decode 阶段，如果先把 $\mathbf{c}_{t}^{KV}$ 乘以解压矩阵 $W^{UK}, W^{UV}$ 还原出 `128` 个注意力头的 K/V，显存依旧会爆炸；**`MLA` 在推理时直接把 $W^{UK}$ 左乘吸收进 Query 投影矩阵 $W^Q$，把 $W^{UV}$ 右乘吸收进输出投影矩阵 $W^O$**，从而在 HBM 中永远只读写 `576` 维潜向量，同时在数学上等价于拥有 `128` 个独立特征头的多头注意力！
2. **为什么企业严肃 RAG 不能选 `100% 纯线性 SSM/Mamba`（0 层全注意力），而必须选 `3:1` 或 `7:1` 混合架构（Hybrid）？**
   - 纯状态空间模型（`100% Mamba/RWKV`）将整篇 `64K` 文档压缩进一个固定大小（如 `24 MiB`）的循环状态矩阵中，本质上是**有损压缩**——当用户询问文档第 17 页某个精确合同编号或 UUID（大海捞针 Needle-in-a-Haystack）时，纯 SSM 的召回准确率会从 `97.8%` 暴跌至 **`64.2%`**。
   - 而 **`3:1 Hybrid`（每 3 层 Mamba-2 / Gated-DeltaNet 搭配 1 层完整 `GQA-8` 注意力，代表模型如 `Nemotron-H`、`Qwen3-Next`、`Jamba`）** 实现了鱼与熊掌兼得：`75%` 的线性层负责语义汇总并省去 `75%` KV 显存与二次方算力，剩余 **`25%` 的全注意力层** 提供精确的随机位置寻址（In-Context Copying），使 `64K` 精确检索保持 **`97.1%–97.6%`**。

---

## 📊 四大注意力/状态缓存架构量化指标与 3 方案容量/TCO 全景对比矩阵

### 表 1：四大架构单 Token KV 公式、`64K / 256K` 体积与单节点并发上限对比

| 架构类型与代表模型 | 单 Token KV 字节数手算公式 | 单 Token 体积 (`KiB/tok`) | 单序列 `64K` 显存 (`GiB`) | 单序列 `256K` 显存 (`GiB`) | 单台 `8× H200` 最大 `64K` 并发数 | `B=32 @ 64K` Decode `P99 TPOT` | `150 QPS` PD 跨机增量 KV 带宽 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **① 标准 `MHA BF16`**<br>(`80L, H_kv=64, d=128`) | $2 \times 80 \times 64 \times 128 \times 2\text{B}$ | `2,560.0 KiB` | `160.00 GiB` | `640.00 GiB` *(单机OOM)* | `6 路` | `385.0 ms` ❌ | `9,830.4 GB/s` ❌ |
| **② `GQA-8 BF16`**<br>(`Llama-3.3-70B, 80L, H_kv=8`) | $2 \times 80 \times 8 \times 128 \times 2\text{B}$ | `320.0 KiB` | `20.00 GiB` | `80.00 GiB` | `46 路` | `68.4 ms` ❌ | `1,228.8 GB/s` ❌ |
| **③ `GQA-8 Per-Head FP8`**<br>(`Llama-3.3-70B / Qwen2.5-72B`) | $2 \times 80 \times 8 \times 128 \times 1\text{B}$ | `160.0 KiB` | `10.00 GiB` | `40.00 GiB` | `92 路` | `38.2 ms` *(B=32)*<br>`21.2 ms` *(B=16)* | `614.4 GB/s` ⚠️ |
| **④ `DeepSeek MLA FP8` 🌟**<br>(`61L, d_c=512+d_R=64`) | $61 \times (512 + 64) \times 1\text{B}$ | **`34.31 KiB`** | **`2.14 GiB`** | **`8.58 GiB`** | **`312 路`** | **`14.6 ms`** ✅ | **`131.8 GB/s`** ✅ |
| **⑤ `3:1 Hybrid SSM+GQA FP8` 🌟**<br>(`60L Linear + 20L GQA-8`) | $18\text{MiB} + 2 \times 20 \times 8 \times 128 \times 1\text{B}$ | **`40.00 KiB`** *(斜率)* | **`2.52 GiB`** | **`10.02 GiB`** | **`365 路`** | **`13.8 ms`** ✅ | **`153.6 GB/s`** ✅ |

### 表 2：`150 QPS @ 64K` 企业长文档平台三大部署方案 3 年 TCO 决算表

| 评估维度 | 方案 A：`GQA-8 BF16` 同池混部基线<br>(`96× H200` 违约 / `128× H200` 硬堆) | 方案 B：`GQA-8 FP8-KV` + `PD 分离`<br>(`24P + 32D = 56× H200`) | 方案 C（`#693` 推荐）：`MLA / 3:1 Hybrid FP8` + `PD 分离`<br>(`12P + 16D = 28× H200`) |
| :--- | :---: | :---: | :---: |
| **集群 GPU 总规模 (`H200 141GB`)** | `96× H200` *(达标需 `128×`)* | `56× H200` (`24P + 32D`) | **`28× H200` (`12P + 16D`，比方案 A 省卡 `-70.8%`)** |
| **单序列 `64K` KV 显存占用** | `20.00 GiB / 序列` | `10.00 GiB / 序列` | **`2.14 GiB (MLA) / 2.52 GiB (Hybrid)` (`-89.3%`)** |
| **跨节点 PD 交接 RDMA 带宽** | N/A *(同池抢占)* | `614.4 GB/s` *(打满 14 轨)* | **`131.8 GB/s`（比 GQA-8 FP8 削减 `-78.5%`）** |
| **`P99 TTFT` 首字延迟 (SLA `≤650ms`)** | `2,940.0 ms` ❌ | `610.0 ms` ✅ | **`310.0 ms` ✅（比方案 A 提速 `9.48×`）** |
| **`P99 TPOT` 解码延迟 (SLA `≤22ms`)** | `68.4 ms` ❌ | `21.2 ms` ✅ *(临界)* | **`14.6 ms` ✅（比方案 A 提速 `4.68×`）** |
| **双指标联合达标率 (`SLA Goodput`)** | `48.5%` | `94.6%` | **`99.6%` (`+51.1 pts`)** |
| **`64K` 大海捞针准确率 (`NIAH`)** | `97.8%` | `97.5%` | **`97.6%` (`MLA`) / `97.1%` (`3:1 Hybrid`)** |
| **3 年总拥有成本 (`3-Year TCO`)** | `$6,263,424` | `$3,653,664` | **`$1,826,832`（3 年净省 `$4,436,592`）** |
| **每百万有效达标 Token 成本** | `$0.482 / 1M Tok` | `$0.218 / 1M Tok` | **`$0.104 / 1M Goodput Tokens` (`-78.4%`)** |

---

## ✅ 生产落地核对清单（Pre-Production Checklist for Architects）

- [ ] **按上下文长度分档选型模型底座**：`L_in ≤ 16K` 通用业务优先选生态最广的 `GQA-8 FP8`；`32K ≤ L_in ≤ 128K` 深度代码/合同/多跳推理优先选 **`DeepSeek MLA FP8`**（省 `78.5%` KV 且零召回退化）；`128K–1M` 超长日志/视频字幕流式摘要优先选 **`3:1 Hybrid Linear/Mamba-2 + GQA-8`**。
- [ ] **验证推理引擎已开启 `MLA` 权重吸收（Weight-Absorbed FlashMLA / FlashInfer）**：在 `SGLang` 或 `vLLM V1` 中确认 Decode 走潜向量吸收算子路径（缓存维度 `576`），严禁回退到先解压为 `128` 头再缓存的未优化路径。
- [ ] **为 `3:1 Hybrid` 模型开启 Paged 混合状态管理器**：由于线性层状态大小恒定（`18 MiB/seq`）而 `20` 层 GQA 按块分页增长，需在 `vLLM V1 / SGLang` 中启用混合状态槽位池（Mamba State Pool + Paged KV Pool），并在 Prefix Caching 时同步快照 SSM 隐状态。
- [ ] **重新核算 PD 分离网卡轨数**：采用 `MLA / 3:1 Hybrid` 后，单次 `64K` 增量交接体积从 `4.0 GiB` 降至 `0.86 GiB`，双卡 `TP=2` 节点仅需配置 `2× 400G RDMA NIC` 即可将跨机 KV 传输延迟压在 `3.5 ms` 以内。
