# 企业级百租户定制大模型服务（`Multi-LoRA Serving`）选型与容量算卡指南：`独立全量微调实例` vs. `S-LoRA / Punica / vLLM 统一分页池 + BGMV 异构合批`（#794）

> **Language / 语言**: **简体中文** | [English](./enterprise-multi-lora-serving-slora-punica-vs-dedicated-sft-sizer-faq.en.md) · [📱 打开交互式 H5 精读与 200 租户 Multi-LoRA 算卡沙盘](../h5/multi-lora-serving-slora-punica-vs-dedicated-sft-lab.html) · [🧮 打开独立交互计算器 (Sizer)](../reports/enterprise-multi-lora-serving-slora-punica-vs-dedicated-sft-sizer.html) · [🃏 查看 7-Card 4:5 评测报告](../reports/enterprise-multi-lora-serving-slora-punica-vs-dedicated-sft-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_multi_lora_serving_slora_punica_vs_dedicated_sft_sizer/README.md) · [返回总目录](../full-catalog-zh.md)

![企业级 200 租户 Multi-LoRA 服务 S-LoRA/Punica vs 独立微调实例算卡总览](../../assets/svg/enterprise-multi-lora-serving-slora-punica-vs-dedicated-sft-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速览）

| 评估维度 | 方案 A：按部门/租户独立部署全量微调模型 (`Dedicated SFT Pools` · 合并小租户后仍需 `80` 组实例) | 方案 B：共享底座 + 阻塞式磁盘按需换入 LoRA (`Naive Disk Swap` · 未命中时读盘阻塞) | 方案 C：静态切分 HBM 槽位 (`Static LoRA Slots` · 异构 Rank 产生 `38%` 显存外部碎片) | 方案 D：**`vLLM / SGLang S-LoRA` 统一分页池 + `BGMV` 异构合批 + `Pinned DDR5` 异步预取** ✅ |
|---|---|---|---|---|
| **目标业务场景（可调基准）** | 集团/SaaS 服务 **`200` 个部门/客户专属微调适配器**（基于 `70B FP8` 底座，LoRA Rank $r \in \{16, 32, 64\}$，均值 `640 MB/adapter`，总流量 `800 QPS` 呈 Zipf 长尾分布） | 同左（前 `15` 个头部租户占 `75%` 流量，后 `185` 个长尾租户占 `25%` 偶发流量） | 同左（要求任意长尾租户调用时 `P99 TTFT ≤ 200ms`，解码 `P99 ITL ≤ 12.0ms`） | 同左（单份 `70GB` 冻结底座常驻 HBM，动态分页混排 KV Cache 与不同 Rank 的 LoRA 权重页） |
| **底座权重与 200 个适配器显存占用** | 每个独立实例重复加载 `70 GB` 底座 = **`5,600 GB` 冗余权重显存**（平均利用率仅 **`12.5%`**） | 单实例仅 `70 GB` 底座 + `8` 个静态槽位，但长尾租户冷未命中频繁触发 SSD 读取 | 固定按最大 $r=64$（`640 MB`）预留静态槽位，导致 $r=16/32$ 适配器浪费 **`38.2%` 显存碎片** | **`70 GB` 共享底座 + `48 GB` HBM 统一分页池（常驻 Top `75` 热适配器）+ `256 GB Pinned DDR5` 全量常驻 `200` 个适配器** |
| **长尾租户切换耗时与合批效率** | `0 ms`（各自独占 GPU，但无法跨租户共享 Batch 算力） | **`1,450 ms` 磁盘反序列化阻塞** ❌ + 不同适配器请求无法合进同一 Batch | `18.0 ms` PCIe 同步拷贝，但不同 Rank 请求仍需拆 Batch 串行执行 | **`2.8 ms` PCIe 5.0 异步预取（与前一层计算 `100%` 重叠）+ `BGMV/MBGMM` 算子支持 32 个不同租户同 Batch 并行解码（仅 `+1.1ms` ITL 开销）** |
| **全群尾延迟 (`P99 TTFT` / `P99 ITL`)** | `128 ms` / `10.2 ms`（靠烧卡换低延迟） | `1,580 ms` ❌ / `26.4 ms` ❌ | `295 ms` ⚠️ / `16.8 ms` ❌ | **`142 ms` ✅ / `11.4 ms` ✅（`87.7 tok/s`，几乎零感知多租户损耗）** |
| **承载 `200` 租户 `@ 800 QPS` 所需卡数** | **`160× H200`（20 台节点）** | **`64× H200`（8 台节点 · 尾延迟违约）** | **`40× H200`（5 台节点）** | **`24× H200`（3 台节点 · 比独立部署少买 `136` 张卡 / `-85.0%`）** |
| **3 年总拥有成本 (3-Yr TCO)** | **`$1,260.0万`** | **`$504.0万`**（SLA 违约不可用） | **`$315.0万`** | **`$189.0万`（3 年累计净省 `$1,071.0万 / -85.0%`）** |

---

## 2. 灵魂拷问 Q&A：为什么给 200 个企业客户各微调一个专属模型后，推理账单直接把 SaaS 毛利吃成负数？（Real-World Pain Points）

### Q1：在 `200` 个定制模型、总流量 `800 QPS` 的长尾分布（Zipf $\alpha=1.2$）下，为什么“按客户独立部署实例”必死无疑？
1. **Zipf 长尾流量的残酷现实**：
   - 在真实的企业多部门或 B2B SaaS 场景中，`200` 个微调模型绝不是均匀接收 `4 QPS/模型`：前 **`15` 个核心租户（`7.5%`）贡献了 `75%` 的请求（`600 QPS`）**，而剩下的 **`185` 个长尾租户（`92.5%`）全天合计只产生 `200 QPS`（平均每个长尾租户仅 `1.08 QPS`，且大量时段处于分钟级静默状态）**。
   - 如果为每个全量 SFT 微调模型（`70B FP8 = 70 GB`）单独起推理实例，即便强行把几个小租户拼在同一台机器上，为了装下数十份完全不同的 `70 GB` 权重，至少需要 **`160× H200`（3 年 TCO 高达 `$1,260.0万`）**，而集群平均算力利用率只有 **`12.5%`**！

2. **单份冻结底座 + LoRA 低秩分解的显存账本**：
   - 若将定制能力收敛为 **冻结 `70B FP8` 共享底座（`70.0 GB`）+ 租户专属 LoRA 适配器（在全部 80 层的 `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` 注入低秩矩阵 $A \in \mathbb{R}^{d \times r},\ B \in \mathbb{R}^{r \times k}$）**：
   - 当 Rank $r = 64$（`FP16`）时，单个 LoRA 适配器的全部体积仅为：
     $$M_{\text{LoRA}}(r=64) \approx \mathbf{640\text{ MB}} \quad (\text{仅为 } 70\text{GB 底座权重的 } \mathbf{0.91\%!})$$
   - 全部 **`200` 个租户的 LoRA 权重加起来只有 $200 \times 0.64\text{ GB} = \mathbf{128.0\text{ GB}}$**——连单台服务器的 `256 GB Pinned Host DDR5` 内存都装不满一半！

### Q2：为什么朴素的“动态加载 LoRA”会在并发合批时崩溃，`S-LoRA`（Unified Paging）与 `Punica BGMV` 算子到底解决了什么？
当一个 Continuous Batching 批次里的 `32` 条请求分别指向 **`24` 个不同的租户 LoRA 适配器（且各自的 Rank $r \in \{16, 32, 64\}$ 各不相同）** 时，传统框架会遇到两大死穴：

1. **死穴 ①：异构请求无法合批（Batching Breakdown）**：
   - 共享底座部分 $Y_0 = X W_0$ 可以将 `32` 条请求拼成一个大矩阵乘法（GEMM）一次性吃满 Tensor Core；但附加的 LoRA 分支 $\Delta Y_i = X_i A_{\text{tenant}(i)} B_{\text{tenant}(i)}$ 每个请求用的权重矩阵都不同！
   - **破局方案（`Punica BGMV / S-LoRA MBGMM` 异构分组矩阵乘向量算子）**：在单次 GPU Kernel 启动中，通过指针数组（Pointer-of-Pointers）同时索引 `32` 个请求各自对应的 LoRA 权重页，并行完成全部异构 Rank 的低秩投影累加，使 **`32` 租户混批 Decode 的每词耗时仅从 `10.3ms` 微增 `+1.1ms` 至 `11.4ms`**！

2. **死穴 ②：KV Cache 与不同 Rank LoRA 权重的显存碎片与换入抖动**：
   - 当高并发流量涌入时，KV Cache 需要扩大、冷门 LoRA 需要腾出显存；若把 KV Cache 和 LoRA 槽位分开静态预留，且按最大 $r=64$ 留槽，会产生 **`38.2%` 的内外部显存碎片**。
   - **破局方案（`S-LoRA Unified Paging` 统一分页池 + 异步层间预取）**：
     - 将 HBM 剩余的 **`48.0 GB`** 划分为统一大小的物理内存页（Page），**同时存放 Paged KV Cache 与 LoRA 权重张量页**（$r=16$ 占 1 页，$r=64$ 占 4 页，**外部碎片 `0%`**），常驻最热的 **`75` 个租户适配器（拦截 `96.4%` 请求）**；
     - 其余 `125` 个长尾适配器全部锁在主机 **`256 GB Pinned DDR5`** 中；当网关或首层 Attention 识别到某个冷门 `adapter_id` 时，立即通过 **PCIe 5.0 独立 DMA 引擎（`54 GB/s`）提前异步预取下一层的 LoRA 权重（仅耗时 `2.8 ms`）**，与当前层的底座 GEMM 计算完美重叠，彻底消灭磁盘冷加载的 `1,450 ms` 尖峰！

---

## 3. 企业级 200 租户 `S-LoRA` 统一分页池与异步预取参考架构图（Reference Architecture）

```mermaid
flowchart TD
    subgraph Traffic["1. 200 个部门/客户专属微调请求 (800 QPS · Zipf 长尾分布)"]
        T1["Top 15 头部租户 (贡献 75% 流量 = 600 QPS · Rank r=32/64)"]
        T2["185 个长尾租户 (贡献 25% 偶发流量 = 200 QPS · Rank r=16/32/64)"]
    end

    subgraph Router["2. Adapter-Aware 亲和网关 (Envoy AI Gateway + 局部性分片)"]
        R1["按 adapter_id 一致性哈希 + 负载水位溢出路由<br/>将全量 200 个适配器哈希收敛至 3 台 8x H200 节点 (每节点仅需重点维护 ~75 个热适配器)"]
        T1 & T2 --> R1
    end

    subgraph Node["3. 单台 8x H200 节点内部：vLLM / SGLang S-LoRA 统一分页引擎"]
        direction TB
        subgraph HBM["GPU HBM3e 显存布局 (单副本 TP=2 = 282 GB 总显存)"]
            M1["冻结共享底座权重 (70B FP8 = 70.0 GB · 200 租户 100% 共享!)"]
            M2["S-LoRA Unified Paged Pool (180.0 GB)<br/>统一分页混排：Paged KV Cache (132 GB) + Top 75 热 LoRA 权重页 (48 GB · 96.4% 命中)"]
        end
        subgraph Host["Host Pinned DDR5 内存池 (256 GB · 全量 200 个 LoRA 适配器 = 128 GB 常驻)"]
            H1["长尾未命中 (3.6% 概率)：在第 L 层计算底座 Y0 = X*W0 的同时<br/>经 PCIe 5.0 (54 GB/s) 异步 DMA 预取第 L+1 层 LoRA 权重 (仅 2.8ms · 90%+ 掩盖)"]
        end
        subgraph Kernel["异构合批计算流 (Continuous Batching 32 Requests Across 24 Adapters)"]
            K1["Step 1: 共享底座稠密 GEMM (Y0 = X * W_base · Tensor Core 满载)<br/>Step 2: Punica BGMV / S-LoRA MBGMM 指针聚集核 (+ ΔY_i = X_i * A_i * B_i · 仅 +1.1ms)"]
        end
        Host <-- "PCIe 5.0 Async Prefetch (2.8ms)" --> M2
        M1 & M2 --> Kernel
    end

    R1 --> Node

    style Node fill:#eff6ff,stroke:#2563eb,stroke-width:2px
    style HBM fill:#ecfdf5,stroke:#059669,stroke-width:2px
```

---

## 4. 四种多租户定制模型部署方案定量对比矩阵（`200` 租户 · `800 QPS`）

| 评估指标 | 方案 A：按租户独立部署全量微调 (`Dedicated SFT`) | 方案 B：共享底座 + 阻塞式磁盘加载 (`Disk Swap`) | 方案 C：静态预留 LoRA 槽位 (`Static Slots`) | 方案 D：**`S-LoRA` 统一分页 + `Pinned DDR5` 异步预取 + `BGMV`** ✅ |
|---|---|---|---|---|
| **底座权重显存总开销** | `5,600 GB`（80 份冗余底座） | `280 GB` | `350 GB` | **`210 GB`（仅 3 台节点共 12 个 `TP=2` 副本）** |
| **HBM 热适配器命中率** | `100%`（独占浪费） | `52.0%` | `78.5%`（受 `38.2%` 异构 Rank 碎片限制） | **`96.4%`（统一分页零外部碎片 + 网关 `adapter_id` 亲和）** |
| **长尾未命中换入耗时** | `0 ms` | **`1,450 ms` ❌（磁盘 I/O 阻塞）** | `18.0 ms`（同步 PCIe 阻塞） | **`2.8 ms` ✅（Pinned DDR5 逐层异步预取，计算掩盖后仅暴露 `0.3ms`）** |
| **32 租户混批解码额外开销** | 不支持跨模型合批 | 不支持跨适配器合批 | `+6.6 ms / tok` | **`+1.1 ms / tok` ✅（`BGMV / MBGMM` 融合算子）** |
| **端到端 `P99 TTFT` / `P99 ITL`** | `128 ms` / `10.2 ms` | `1,580 ms` ❌ / `26.4 ms` ❌ | `295 ms` ⚠️ / `16.8 ms` ❌ | **`142 ms` ✅ / `11.4 ms` ✅（`87.7 tok/s`）** |
| **所需集群规模与 3 年 TCO** | `160× H200`（`$1,260.0万`） | `64× H200`（`$504.0万`） | `40× H200`（`$315.0万`） | **`24× H200`（`$189.0万` · 3 年净省 `$1,071.0万 / -85.0%`）** |

---

## 5. 生产落地核对清单（Pre-Production Solution Architect Checklist）

- [ ] **1. 严禁为 `< 30 QPS` 的垂直部门或定制租户单独部署全量微调（Full SFT）实例**：统一收敛至冻结基座（`70B FP8`）+ **LoRA 适配器（$r \in \{16, 32, 64\}$）**，将每租户增量权重从 `70 GB` 压缩 `109×` 至 `640 MB`。
- [ ] **2. 将全量租户适配器预加载至宿主机 `Pinned Host DDR5` 并禁用运行时磁盘反序列化**：`200` 个适配器仅占 `128 GB` 主机内存，必须通过 `mmap + cudaHostRegister` 锁定在宿主机物理内存中，确保长尾冷请求通过 PCIe 5.0 在 **`2.8 ms`** 内异步换入。
- [ ] **3. 在 AI Gateway 层开启基于 `adapter_id` 的有界负载一致性哈希（Bounded-Load Consistent Hashing）**：将同一租户的请求优先路由至已缓存该 LoRA 权重的 `vLLM/SGLang` 副本（将 HBM 热命中率从随机轮询的 `68%` 推升至 **`96.4%`**），当某热门租户突发流量超过单副本阈值 `85%` 时自动溢出至次级副本。
