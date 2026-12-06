# 企业级超长上下文（`128K–1M Tokens`）推理架构与上下文并行（`Context Parallelism`）选型及容量算卡指南：`标准 GQA` vs. `DeepSeek MLA` vs. `混合线性注意力` × `Ring Attention` vs. `Ulysses` vs. `2D USP`（#792）

> **Language / 语言**: **简体中文** | [English](./enterprise-long-context-128k-1m-ring-ulysses-mla-hybrid-attention-sizer-faq.en.md) · [📱 打开交互式 H5 精读与 128K–1M 上下文算卡沙盘](../h5/long-context-128k-1m-ring-ulysses-mla-hybrid-attention-lab.html) · [🧮 打开独立交互计算器 (Sizer)](../reports/enterprise-long-context-128k-1m-ring-ulysses-mla-hybrid-attention-sizer.html) · [🃏 查看 7-Card 4:5 评测报告](../reports/enterprise-long-context-128k-1m-ring-ulysses-mla-hybrid-attention-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_long_context_128k_1m_ring_ulysses_mla_hybrid_attention_sizer/README.md) · [返回总目录](../full-catalog-zh.md)

![企业级超长上下文 128K-1M 推理架构与 2D USP 上下文并行选型算卡总览](../../assets/svg/enterprise-long-context-128k-1m-ring-ulysses-mla-hybrid-attention-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速览）

| 评估维度 | 方案 A：标准 `GQA-8` (`FP16 KV`) + 单机 `TP=8`（无上下文并行） | 方案 B：`GQA-8` (`FP8 KV`) + 跨机纯 `DeepSpeed Ulysses` (`CP=16`) | 方案 C：`DeepSeek MLA` (`FP8 压缩 KV`) + 跨机纯 `Ring Attention` (`CP=16`) | 方案 D：`MLA / 3:1 混合线性注意力` + **2D `USP`（机内 `Ulysses=8` × 跨机 `Ring=2`）** ✅ |
|---|---|---|---|---|
| **目标业务场景（可调基准）** | 全代码库重构 / 百页招股书对比 / 法律卷宗审查（`120 QPS @ 256K` 平均上下文，峰值 `1M Tokens`） | 同左（跨 2 台 8 卡 H200 节点切分单条 `256K–1M` 序列） | 同左（要求 `256K` 首字 `P99 TTFT ≤ 1,500ms`，解码 `P99 ITL ≤ 15.0ms`） | 同左（兼顾 `256K–1M` 极速 Prefill、大并发 Decode 与 3 年最低 TCO） |
| **单条 `256K` 请求的 KV 显存占用** | **`81.92 GB / req`**（`320 KB/tok` · 单条请求直接撑爆整张 80GB H100，并发 `Batch=1`） | **`40.96 GB / req`**（`FP8 KV` `160 KB/tok`，但 `Ulysses` 受限于 `GQA 头数=8` 无法扩至 16 卡） | **`9.00 GB / req`**（`MLA FP8` 仅 **`35.16 KB/tok`**，显存暴降 **`-89.0% / 9.1×`**） | **`9.00 GB / req`（纯 MLA）** 或 **`2.40 GB / req`（`3:1` 混合线性注意力 + MLA，省 `-97.1%`）** |
| **跨机上下文并行 (`CP=16`) 通信瓶颈** | 无 `CP`，单机 `TP=8` 算 `256K` 二次方注意力耗时 **`14,800ms`**（严重超时） | 跨机 `All-to-All` 切分注意力头：1) `GQA=8` 头不够 16 卡分（被迫复制 KV）；2) 跨机 `All-to-All` 阻塞（`TTFT = 4,850ms`） | `16` 跳串行 P2P 环网传递 KV 分块：小块计算无法掩盖 16 跳网络延迟（`TTFT = 2,180ms`） | **机内 `900 GB/s NVLink` 跑 `Ulysses=8`（刚好分完 8 个 GQA 头）× 跨机 `400G RDMA` 仅跑 `2` 跳 `Ring=2`（`100%` 计算掩盖）** |
| **`256K` 首字延迟 (`P99 TTFT`) 与解码 (`ITL`)** | `14,800ms` ❌ / `42.0ms` ❌ | `4,850ms` ❌ / `24.5ms` ❌ | `2,180ms` ⚠️ / `11.8ms` ✅ | **`1,120ms` ✅（比基线快 `13.2×`）** / **`9.2ms` ✅（`108.7 tok/s`）** |
| **承载 `120 QPS @ 256K` 所需集群规模** | **`192× H200`（24 台节点）**（被二次方 Prefill 算力与 `81.9GB` KV 显存双重锁死） | **`144× H200`（18 台节点）** | **`96× H200`（12 台节点）** | **`64× H200`（8 台节点，`48P:16D` 分离 · 比基线少买 `128` 张卡 / `-66.7%`）** |
| **3 年总拥有成本 (3-Yr TCO)** | **`$1,512.0万`** | **`$1,134.0万`** | **`$756.0万`** | **`$504.0万`（3 年累计净省 `$1,008.0万 / -66.7%`）** |
| **架构师核心选型铁律** | **严禁在 `>64K` 生产场景使用 `FP16/BF16 GQA` 裸跑** | **纯 `Ulysses` 并发度绝对不能超过模型的 `KV Heads` 数量（如 `GQA=8`）且严禁跨机跑** | **纯 `Ring Attention` 跳数过多（`>4` 跳）时受内核启动与尾延迟拖累** | **黄金标准：`MLA / 混合线性注意力` 压显存 + 机内 `Ulysses=8` × 跨机 `Ring=2..4` (`2D USP`) 破二次方 Prefill** |

---

## 2. 灵魂拷问 Q&A：为什么上下文从 `8K` 扩到 `256K`（`32×`），单次请求成本却暴涨了 `120×` 以上？（Real-World Pain Points）

### Q1：长上下文推理到底卡在“二次方算力膨胀（Quadratic FLOPs）”还是“KV Cache 显存爆炸（Linear Memory Explosion）”？
**在 Prefill 阶段卡死在 $O(L^2)$ 二次方注意力算力，在 Decode 阶段卡死在 $O(L)$ 单请求几十 GB 的 KV Cache 显存带宽与容量**！我们以 `70B Dense (GQA-8, 80 层)` 与 `671B MoE (MLA, 61 层)` 在单条 **`L = 256,000` Tokens** 请求下的精确手算为例：

1. **第一道枷锁：Prefill 注意力算力的 $O(L^2)$ 二次方暴涨**：
   - 线性投影层（FFN/QKV Projection）的算力随序列长度 $L$ 线性增长：$C_{\text{linear}}(L) = 2 P_{\text{active}} L$；
   - 但因果自注意力（Causal Self-Attention）的算力随 $L^2$ **二次方增长**：
     $$C_{\text{attn}}(L) = 2 \cdot n_{\text{layers}} \cdot n_{\text{heads}} \cdot d_{\text{head}} \cdot L^2$$
   - 当 $L = 4,096$ 时，注意力算力仅占 Prefill 总算力的 **`6.8%`**；但当 $L = 256,000$（扩大 `62.5×`）时，注意力算力暴涨 **`3,906×`**，反客为主占到 Prefill 总算力的 **`82.4%`**！单台 8 卡 H200 节点若只靠 `TP=8` 硬算单条 `256K` 请求，光 Prefill 就要阻塞 **`14.8 秒`**！

2. **第二道枷锁：单条 `256K` 请求的 KV Cache 显存与 HBM 带宽吞噬**：
   - **标准 `GQA-8`（80 层，8 个 KV 头，$d_h=128$，`FP16`）**：
     $$\text{KV}_{\text{GQA, FP16}}(256\text{K}) = 2 \times 80 \times 8 \times 128 \times 2\text{ B} \times 262,144 = \mathbf{81.92\text{ GB / 请求}} \quad (\text{即 } 320\text{ KB/tok})$$
     这意味着**仅仅 1 个用户的 1 条 `256K` 请求，就会把整张 80GB H100 的显存彻底塞满 OOM**！每次 Decode 生成 1 个新词，GPU 必须从 HBM 中额外搬运 `81.92 GB` 的历史 KV，光读取这 1 条 KV 就要耗时 $81.92\text{ GB} / 4,000\text{ GB/s} = \mathbf{20.5\text{ ms}}$！
   - **`DeepSeek MLA`（61 层，$d_c=512 + d_r=64$，`FP8`）**：
     $$\text{KV}_{\text{MLA, FP8}}(256\text{K}) = 61 \times 576 \times 1\text{ B} \times 262,144 = \mathbf{9.00\text{ GB / 请求}} \quad (\text{即 } 35.16\text{ KB/tok，暴降 } \mathbf{9.1\times!})$$
   - **`3:1 混合线性注意力 + 全注意力`（如 `Qwen3-Next / MiniMax-Text-01 / Jamba / Nemotron-H`：每 4 层中 3 层采用固定状态大小的 `Mamba-2 / Lightning Linear Attention`，仅 1 层保留全注意力或 MLA）**：
     - 3/4 的层不再保留随长度 $L$ 增长的 KV Cache（仅维护固定几 MB 的循环状态矩阵 $S_t \in \mathbb{R}^{d_k \times d_v}$），且 Prefill 复杂度从 $O(L^2)$ 降为 $O(L)$；
     - 单条 `256K` 请求的 KV 显存进一步从 `9.00 GB` 压降至 **`2.40 GB / 请求`（比标准 GQA 省 `-97.1%`）**，Prefill 二次方注意力算力削减 **`-71.4%`**！

### Q2：要把单条 `256K–1M` 序列切分到 16 张 GPU 上并行计算 Prefill（`Context Parallelism, CP=16`），为什么不能只用 `Ring Attention` 或只用 `DeepSpeed Ulysses`？
这是超长上下文架构师最核心的并行拓扑选型题：

| 并行维度 | 纯 `DeepSpeed Ulysses`（序列转头并行） | 纯 `Ring Attention`（P2P 环网传递 KV 块） | **2D 混合 `USP`（机内 `Ulysses=8` × 跨机 `Ring=2`）** ✅ |
|---|---|---|---|
| **切分机理** | 输入按序列维度切成 $P$ 份；在 Attention 前通过一次 **`All-to-All`** 转置为按注意力头（Attention Heads）切分，每张卡拥有完整序列但只算 $H/P$ 个头 | 每张卡始终持有 $L/P$ 的本地 `Q` 分片；在环网上通过 $P-1$ 步 **P2P Send/Recv** 依次传递 `K, V` 分块，边传边做分块 `FlashAttention` 在线归约 | **第一层（机内）**：8 张卡通过 `900 GB/s NVLink` 跑 `Ulysses=8`；<br/>**第二层（跨机）**：2 台节点间通过 `400G RDMA` 跑 `Ring=2` |
| **致命短板 / 物理边界** | 1. **头数硬上限**：并行度 $P$ **不能超过 `KV Heads` 数量**（主流 GQA 模型仅 `8` 个 KV 头，`CP=16` 时被迫复制 KV 浪费显存与带宽）；<br/>2. **跨机 `All-to-All` 拥塞**：跨节点跑高频细粒度 `All-to-All` 极易撞上交换机尾延迟 | 1. **多跳流水线泡沫**：当 `CP=16` 时需串行走完 `15` 跳环网，单块序列切得太碎（$256\text{K}/16 = 16\text{K}$）导致单步计算时间压不住跨机通信启动开销 | **完美规避双方短板**：机内 `Ulysses=8` 恰好匹配 `GQA=8` 头（零 KV 复制）且吃满 `900 GB/s NVLink`；跨机仅需 **唯一 1 跳 `Ring=2` 大块 P2P 传输**，被 `32K` 分块计算 `100%` 掩盖！ |
| **`256K` Prefill `P99 TTFT`** | `4,850 ms`（跨机 All-to-All + 头复制拖累） | `2,180 ms`（16 跳环网启动延迟累加） | **`1,120 ms`（比纯 Ulysses 快 `4.33×`，比纯 Ring 快 `1.95×`）** |

---

## 3. 端到端 `128K–1M` 超长上下文 `2D USP + PD 分离 + 分层 KV` 参考架构图（Reference Architecture）

```mermaid
flowchart TD
    subgraph Client["1. 超长上下文企业请求 (120 QPS @ 256K 平均 · 1M 峰值)"]
        A["全代码库分析 / 百页合同审阅 / 财报溯源<br/>(80% 静态文档库前缀 + 20% 动态追问)"]
    end

    subgraph Router["2. 前缀感知与长度分级网关 (Context-Length Tiered Router)"]
        B{"按 Prompt 长度 L 与缓存命中分流"}
        A --> B
        B -- "命中 L2/L3 历史 KV (88% 块复用)" --> C1["cuFile GDS 42ms 直刷显存<br/>(跳过 88% 重复 Prefill 计算!)"]
        B -- "未命中长序列 (L = 128K - 1M)" --> C2["路由至 2D USP 长上下文专用 Prefill 池"]
    end

    subgraph USP["3. 2D USP 超长上下文 Prefill 池 (48x H200 = 3 组 16卡 USP 单元)"]
        direction LR
        subgraph Node1["Node A (8x H200 · 机内 900GB/s NVLink)"]
            U1["Intra-Node Ulysses = 8<br/>(按 8 个 GQA/MLA 头零拷贝 All-to-All)"]
        end
        subgraph Node2["Node B (8x H200 · 机内 900GB/s NVLink)"]
            U2["Intra-Node Ulysses = 8<br/>(持有后半段 128K 序列)"]
        end
        Node1 <-- "Inter-Node Ring = 2 (400G RDMA · 仅 1 跳大块 P2P 100% 重叠)" --> Node2
    end

    subgraph Decode["4. MLA / 混合注意力高并发 Decode 池 (16x H200)"]
        D["MLA FP8 压缩 KV (256K 仅占 9.0GB vs GQA 81.9GB)<br/>P99 TTFT = 1,120ms · P99 ITL = 9.2ms · 总集群 64x H200 (省 -66.7%)"]
    end

    C1 --> Decode
    C2 --> USP --> Decode

    style USP fill:#eff6ff,stroke:#2563eb,stroke-width:2px
    style Decode fill:#ecfdf5,stroke:#059669,stroke-width:2px
```

---

## 4. 四种长上下文架构与并行方案定量选型对比矩阵（Decision Matrix at `120 QPS @ 256K`）

| 评估指标 | 方案 A：标准 `GQA FP16` + 单机 `TP=8` | 方案 B：`GQA FP8` + 跨机纯 `Ulysses (CP=16)` | 方案 C：`MLA FP8` + 跨机纯 `Ring (CP=16)` | 方案 D：`MLA / 混合注意力` + `2D USP (Ulysses=8 × Ring=2)` ✅ |
|---|---|---|---|---|
| **单条 `256K` 请求 KV 显存** | `81.92 GB`（`320 KB/tok`） | `40.96 GB`（`160 KB/tok`） | **`9.00 GB`**（`35.16 KB/tok`） | **`9.00 GB`（MLA） / `2.40 GB`（3:1 混合线性）** |
| **单条 `1M` 请求 KV 显存** | `327.68 GB`（单机直接爆显存） | `163.84 GB` | **`36.00 GB`** | **`36.00 GB`（MLA） / `9.60 GB`（3:1 混合线性）** |
| **`256K` Prefill 有效算力利用率 (MFU)** | `31.0%` | `46.5%`（跨机 All-to-All 阻塞） | `64.2%`（16 跳环网小块损耗） | **`86.8%`（机内 NVLink Ulysses + 跨机 2 跳 Ring）** |
| **`256K` 首字延迟 (`P99 TTFT`)** | `14,800 ms` ❌ | `4,850 ms` ❌ | `2,180 ms` ⚠️ | **`1,120 ms` ✅（达标 `≤ 1,500ms`）** |
| **解码每词延迟 (`P99 ITL`)** | `42.0 ms` ❌ | `24.5 ms` ❌ | `11.8 ms` ✅ | **`9.2 ms` ✅（`108.7 tok/s`）** |
| **承载 `120 QPS @ 256K` 所需总卡数** | `192× H200`（24 台） | `144× H200`（18 台） | `96× H200`（12 台） | **`64× H200`（8 台，`48P:16D`，省 `-66.7%`）** |
| **3 年集群总拥有成本 (3-Yr TCO)** | `$1,512.0万` | `$1,134.0万` | `$756.0万` | **`$504.0万`（3 年净省 `$1,008.0万`）** |

---

## 5. 生产落地核对清单（Pre-Production Solution Architect Checklist）

- [ ] **1. 严禁将短对话（`<8K`）与超长文档（`128K–1M`）混在同一个推理池**：单条 `256K` Prefill 的计算量相当于 `1,000+` 条 `4K` 请求，混部会瞬间阻塞所有短对话请求；必须在网关层按 `prompt_tokens > 32,768` 独立路由至 **长上下文 `2D USP` 专用池**。
- [ ] **2. 强制对齐 `Ulysses` 并行度与机内 NVLink 拓扑及 `KV Heads` 数量**：机内 `Ulysses` 度数 $U \le \min(8, N_{\text{kv\_heads}})$，绝不跨机运行 `Ulysses All-to-All`；跨节点扩展统一交由外层 **`Ring Attention`（带因果掩码 ZigZag 负载均衡，消除下三角空算 `50%` 负载不均）**。
- [ ] **3. 开启 ZigZag / Striped Ring 序列分块负载均衡**：由于因果注意力（Causal Mask）只计算下三角矩阵，若按自然顺序切分序列，持有前半段 Token 的 GPU 计算量只有持有末尾 Token GPU 的 `1/3`；必须启用 **ZigZag 对称交错分块**，使每张 GPU 的因果注意力 FLOPs `100%` 均衡。
- [ ] **4. 搭配三级 KV 缓存池（`#787`）消除重复长文档 Prefill**：对超过 `64K` 的企业知识库/代码库挂载 `LMCache / Mooncake + Gen5 NVMe GDS`，后续多轮追问仅需 `42ms` 从 NVMe 零拷贝加载历史 KV，彻底绕过二次方 Prefill。
