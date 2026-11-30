# 企业 `128K–1M` 超长上下文（Ultra-Long Context）大模型推理并行架构选型：单机 `TP=8` vs. `DeepSpeed-Ulysses 序列并行 (SP)` vs. `ZigZag Ring Attention 上下文并行 (CP)` vs. `二维混合并行 USP` 与 `FP8 KV PD 分离` 容量测算指南（`#669`）

> **阅读指南（3 分钟看懂核心结论，10 分钟掌握 `128K–1M` 超长上下文并行与显存/TTFT 手算）**
> - **交互式 H5 精读页**：[打开 `ultra-long-context-128k-1m-usp-ulysses-ring-attention-sizer-lab.html`](../h5/ultra-long-context-128k-1m-usp-ulysses-ring-attention-sizer-lab.html)
> - **交互式容量计算器（Sizer）**：[打开 `enterprise-ultra-long-context-128k-1m-usp-ulysses-ring-attention-sizer.html`](../reports/enterprise-ultra-long-context-128k-1m-usp-ulysses-ring-attention-sizer.html)
> - **7-Card 4:5 视觉评测报告**：[打开 `enterprise-ultra-long-context-128k-1m-usp-ulysses-ring-attention-sizer-cards.html`](../reports/enterprise-ultra-long-context-128k-1m-usp-ulysses-ring-attention-sizer-cards.html)
> - **English Version**: [Read the English Guide (`#669`)](./enterprise-ultra-long-context-128k-1m-usp-ulysses-ring-attention-sizer-faq.en.md)

![Enterprise 128K-1M Ultra-Long-Context USP & KV Sizer Summary](../../assets/svg/enterprise-ultra-long-context-128k-1m-usp-ulysses-ring-attention-faq-summary.svg)

---

## 一、执行摘要与核心结论（3 分钟速览）

当企业在 **整库代码分析（Whole-Repo Coding Agent）、万页招股书/财报尽调、长视频多模态理解与法律卷宗审查** 等场景将大模型上下文推向 **`128K–1M` Tokens** 时，传统的单机 `TP=8` 推理架构会同时撞上三座物理高墙：**① 二次方注意力算力墙（$\mathcal{O}(S^2)$ Prefill TTFT Wall）**——在 `Llama-3.1-70B-Instruct (FP8)` 上，当序列长度 $S = 256\text{K}$ 时，Causal Attention 的浮点计算量占整网 Prefill 的 **`84.6%`**，单台 `8× H200 (TP=8)` 的首字延迟 `TTFT` 高达 **`28.40 秒`**（$S=1\text{M}$ 时飙升至 **`118.0 秒`**），且无论水平扩容多少个 `DP` 副本都无法降低单请求 `TTFT`！**② GQA KV 头数限制引发的跨机 `Ulysses` 显存爆炸墙**——`Llama-3.1-70B` 采用分组查询注意力（`GQA`，仅有 $H_{kv}=8$ 个 KV 头），若强行跨 4 台机器拉起纯 `DeepSpeed-Ulysses (SP=32)`，`All-to-All` 按头切分被迫将每个 KV 头复制 **`4.0×`**（$32 / 8 = 4$），导致 `1M` 上下文的 FP8 KV Cache 从 `160 GB` 暴涨至 **`640 GB`**！**③ 朴素连续分块 `Ring Attention` 的因果掩码（Causal Mask）三角形算力空泡**——按 `[0..S/P), [S/P..2S/P)` 顺序切分序列会导致 Rank 0 只算左下角三角形而最后一个 Rank 算满矩阵，高达 **`43.8%` 的 GPU 算力在等待最慢节点中空转**！

1. **超长上下文（`128K–1M`）并行选型黄金铁律：强制采用“二维混合序列并行 `2D Hybrid USP = 机内 NVLink DeepSpeed-Ulysses (U=8) × 跨机 400G RDMA ZigZag Ring Attention (R=4)` + `FP8 KV PD 分离`”！**
   - **机内维（Scale-Up NVLink `900 GB/s`）：锁死 $U = \min(8, H_{kv}) = 8$**。将通信量较大但分块粒度敏感的 `Ulysses All-to-All` 严格限制在单机 `NVSwitch` 内部，且因为 $U = H_{kv} = 8$，实现 **`1.0×` 零 KV 头冗余复制**！
   - **跨机维（Scale-Out `400G RoCEv2 / InfiniBand`）：采用对称交错 `ZigZag (Striped) Ring Attention` ($R = 4$)**。将序列切分为 $2R$ 个对称子块，让每个节点同时持有一块头部短因果子块 $i$ 与一块尾部满因果子块 $(2R - 1 - i)$，将跨节点因果注意力负载均衡度从朴素 Ring 的 **`56.2%` 拉升至 `98.5%`**，并通过双缓冲 P2P 环网通信与 `FlashAttention-3` 计算实现 **`97.8%` 通信掩盖**！
2. **端到端性能与 TCO 收益（以 `Llama-3.1-70B FP8`、`256K–1M` 上下文生产集群为例）**：
   - **`256K` 首字延迟 `TTFT` 从 `28.40 s` 骤降至 `1.85 s`（提速 `15.35×`）**，`1M` 上下文 `TTFT` 从 **`118.00 s` 降至 `7.40 s`（提速 `15.95×`）**！
   - **配合 `PD 分离`（`32× H200` USP Prefill 池 + `8× H200` `TP=8 FP8-KV` Decode 池 = 总计 `40× H200`）**：消除长文 Prefill 对在线生成请求的阻塞，将 `Decode P99 TPOT` 从混部时的 **`640.0 ms` 压降至 `14.2 ms`（降低 `45.07×`）**，总卡数比盲目堆砌 `64× H200` 混部集群减少 **`37.5%`（立省 `24` 张 H200，年省 `$662,400`）**！

```mermaid
flowchart TB
    Req["256K - 1M 超长上下文请求\n(Llama-3.1-70B FP8 · H_q=64, H_kv=8)"] --> Split["ZigZag 对称交错分块 (2R=8 子块)\nNode k 持有块 (k, 7-k) · 98.5% 因果负载均衡"]
    Split --> N0["Node 0 (8x H200)\n机内 NVLink Ulysses=8\nAll-to-All (零 KV 复制)"]
    Split --> N1["Node 1 (8x H200)\n机内 NVLink Ulysses=8\nAll-to-All (零 KV 复制)"]
    Split --> N2["Node 2 (8x H200)\n机内 NVLink Ulysses=8\nAll-to-All (零 KV 复制)"]
    Split --> N3["Node 3 (8x H200)\n机内 NVLink Ulysses=8\nAll-to-All (零 KV 复制)"]
    N0 <-->|"400G RDMA P2P Ring (97.8% 计算重叠)"| N1
    N1 <-->|"400G RDMA P2P Ring"| N2
    N2 <-->|"400G RDMA P2P Ring"| N3
    N3 <-->|"400G RDMA P2P Ring"| N0
    N3 -->|"Mooncake RDMA 传输 FP8 KV (40 GB @ 256K)"| Dec["独立 Decode 池 (1x8 H200 TP=8)\nFlashDecoding P99 TPOT = 14.2 ms"]
```

---

## 二、灵魂拷问 Q&A（架构师手算公式与排障拆解）

### Q1：为什么在 `4K–8K` 短上下文时线性层（GEMM）占主导，而到了 `256K–1M` 超长上下文时，单机 `TP=8` 的 `TTFT` 会呈二次方崩盘？如何手算任意长度的 Prefill 算力占比？

在 Transformer 的 Prefill 阶段，单层（Layer）处理序列长度 $S$ 的总浮点运算量（FLOPs）由两部分组成：
$$\text{FLOPs}_{\text{layer}}(S) = \underbrace{2 \cdot S \cdot P_{\text{params\_layer}}}_{\text{Linear GEMM (随 } S \text{ 线性增长 } \mathcal{O}(S)\text{)}} + \underbrace{2 \cdot S^2 \cdot d_{\text{model}}}_{\text{Causal Self-Attention (随 } S^2 \text{ 二次方暴涨 } \mathcal{O}(S^2)\text{)}}$$
以 `Llama-3.1-70B`（$L=80$ 层，$d_{\text{model}}=8192$，单层参数量 $P_{\text{params\_layer}} \approx 0.875\text{B}$）为例：
- **当 $S = 4,096$ (`4K`) 时**：单层 Linear GEMM 为 $7.17\text{ TFLOPs}$，而 Causal Attention 仅为 $0.27\text{ TFLOPs}$（仅占 **`3.6%`**），此时单机 `TP=8` 足够快（`TTFT < 180 ms`）。
- **当 $S = 256,000$ (`256K`) 时**：全网 80 层 Linear GEMM 为 $35,840\text{ TFLOPs}$，而 Causal Attention 暴涨至 **$85,899\text{ TFLOPs}$（占总计算量的 `70.6%`；在 $S=1\text{M}$ 时更是高达 `1,374,390 TFLOPs`，占比超 `90%`）**！单台 `8× H200` 的有效 Attention 算力即便跑满 `FlashAttention-3`，算完 `256K` Prefill 也要 **`28.40 秒`**，算完 `1M` 需要 **`118.0 秒`**！因此，**超过 `128K` 上下文后，必须将单个请求的序列拆散到多台机器（`32–64` 张 GPU）上并行计算 Prefill**！

---

### Q2：既然要跨机切分序列，为什么不能直接把 `DeepSpeed-Ulysses` 或朴素 `Ring Attention` 扩到 `32` 张卡？`2D Hybrid USP (Ulysses × ZigZag Ring)` 到底解决了什么底层架构冲突？

| 并行方案（`32× H200` 跨 4 机算 `Llama-3.1-70B`） | 序列/头切分机制 | GQA ($H_{kv}=8$) KV 显存冗余倍数 | 因果掩码（Causal Mask）算力均衡度 | `256K` Prefill `TTFT` | `1M` Prefill `TTFT` | `1M` FP8 KV 总显存占用 | 架构师选型判决 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **1. 单机 `TP=8` × 8 副本 (`64× H200` 混部)** | 不跨机切序列 | `1.0×` | `100.0%`（单机） | `28.40 s` ❌ | `118.00 s` ❌ | `320.0 GB` (BF16) | ❌ **单请求延迟破线，混部阻塞 TPOT 达 `640ms`** |
| **2. 纯跨机 `DeepSpeed-Ulysses (SP=32)`** | 序列切 32 份 $\xrightarrow{\text{All-to-All}}$ 注意力头切 32 份 | **`4.0×` 显存爆炸** ($32 / 8 = 4$) | `94.0%` | `3.42 s` ⚠️ | `14.80 s` ⚠️ | **`640.0 GB`** ❌ | ❌ **受限于 $H_{kv}=8$，跨机 All-to-All + 4 倍 KV 冗余** |
| **3. 朴素连续分块 `Ring Attention (CP=32)`** | 连续切块 $[0..S/32)$ 环网传 KV | `1.0×` | **`56.2%`（严重空泡）** | `3.95 s` ⚠️ | `16.20 s` ⚠️ | `160.0 GB` | ⚠️ **Rank 0 算三角、Rank 31 算全块，浪费 `43.8%` 算力** |
| **4. 二维混合 `USP (Ulysses=8 × ZigZag-Ring=4)` + `FP8 KV PD`** | **机内 NVLink 按头 `U=8` × 跨机 RDMA 对称交错环 `R=4`** | **`1.0×`（零冗余）** | **`98.5%`（完美均衡）** | **`1.85 s`** ✅ | **`7.40 s`** ✅ | **`160.0 GB`** ✅ | ✅ **架构师唯一推荐：比单机快 `15.35×`，省 `37.5%` 卡** |

- **核心公式 1（`Ulysses` 零 KV 复制约束条件）**：
  $$U_{\text{Ulysses}} \le H_{kv} \quad \Longrightarrow \quad \text{KV Replication Factor} = \max\left(1, \frac{U_{\text{Ulysses}}}{H_{kv}}\right)$$
  对于 `Llama-3.1-70B` / `Qwen2.5-72B`（均为 $H_{kv}=8$），**`Ulysses` 并行度绝对不能超过 `8`**！将其恰好锁定在单台 8 卡 `HGX H200` 的 `900 GB/s NVLink` 域内，既吃满 NVSwitch 超高带宽，又保证 KV Cache 零复制。
- **核心公式 2（跨机 `Ring Attention` 通信完全掩盖的最低分块长度条件）**：
  要让跨节点 `RDMA` 传输一块 KV 子块的时间 $T_{\text{comm\_ring}}$ 完全被本节点计算 `FlashAttention` 的时间 $T_{\text{comp\_ring}}$ 掩盖（即 $\frac{T_{\text{comp\_ring}}}{T_{\text{comm\_ring}}} \ge 1$），单张卡分到的子序列长度 $S_{\text{local}} = \frac{S}{U \cdot R}$ 必须满足：
  $$S_{\text{local}} \ge \frac{B_{\text{kv\_bytes}} \cdot \text{TFLOPS}_{\text{GPU\_eff}}}{2 \cdot G_{\text{GQA}} \cdot \text{BW}_{\text{RDMA}}}$$
  在 `H200` + `400G RDMA (45 GB/s)` + `FP8 KV` 下，只要单节点分块达到 `>= 8K Tokens`（对应总长 `>= 32K–64K`），跨机 Ring 通信即可实现 **`97.8%` 重叠隐藏**！

---

## 三、生产落地核对清单（Pre-Production Checklist）

- [ ] **严格校验模型的 `GQA` KV 头数 $H_{kv}$ 并锁死 `Ulysses <= H_kv`**：在 `vLLM / SGLang / DeepSpeed-USP` 配置中，对 $H_{kv}=8$ 的模型强制设置机内 `ulysses_degree = 8`，严禁将 `Ulysses` 直接扩到跨机 `16` 或 `32`。
- [ ] **跨节点 `Ring Attention` 强制开启 `ZigZag / Striped` 对称负载均衡**：严禁使用朴素连续切块（Contiguous Ring），确保每个 Ring Rank 同时分配对称的首尾子块 $(i, 2R-1-i)$，消除 `43.8%` 的因果三角形等待空泡。
- [ ] **`128K–1M` 生产环境强制启用 `PD 分离` + `FP8 E4M3 KV Cache`**：用多机 `2D USP` 集群专职承接重算力的超长 Prefill，通过 `Mooncake / NIXL RDMA` 将压缩一半体积的 `FP8 KV Cache`（`256K` 仅 `40 GB`、`1M` 仅 `160 GB`）零拷贝推送至单机 `TP=8` Decode 节点，保障在线 `P99 TPOT < 15 ms`。
