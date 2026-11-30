# 企业百租户多 LoRA 动态混部推理（Multi-LoRA Serving: `S-LoRA` / `Punica` / `vLLM`）vs. 独立微调底座实例架构选型、分级适配器缓存池与 PCIe 热加载容量规划指南

> **Language / 语言**: **简体中文** | [English](./enterprise-multi-lora-adapter-serving-pool-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/multi-lora-adapter-serving-pool-sizer-lab.html) · [🧮 HTML 容量计算器](../reports/enterprise-multi-lora-adapter-serving-pool-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-multi-lora-adapter-serving-pool-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_multi_lora_adapter_serving_pool_sizer/README.md) · [返回总目录](../full-catalog-zh.md)

![企业 500 租户多 LoRA 动态混部推理与三级缓存架构总览图](../../assets/svg/enterprise-multi-lora-adapter-serving-pool-faq-summary.svg)

---

## 一、3 分钟核心结论卡片（Executive Summary）

> **核心架构决断（The Golden Rule of Multi-LoRA Serving）**：
> 在 B2B SaaS、金融投研、政企法务与多业务线 Copilot 场景中，企业往往基于同一个 `Llama-3.3-70B-FP8` 通用底座微调出 **`500 个` 租户/领域专属 LoRA 适配器（`r=64`，全线性层 `q/k/v/o/gate/up/down`）**。
> 1. **切勿为中长尾租户部署“合并权重独立实例（Merged Full-Weight Pods, $W' = W_0 + BA$）”**：哪怕只为头部 `64` 个租户各部署 1 个 `TP=2` 独立副本，也需要 **`128 张 H200`（年化 `$213.0万`）**，平均 GPU 利用率仅 **`11.8%`**，且剩余 `436` 个长尾租户完全无法服务（若为全部 `500` 个租户部署独立副本则需 **`1,000 张 H200` / `$1,664万/年`**）。
> 2. **切勿在无租户亲和路由（Stateless Round-Robin）或无主机内存锁页缓存（Uncached Disk/NFS）下裸跑 Multi-LoRA**：无缓存按需从磁盘加载 `1.66 GB`（`BF16`）/ `0.83 GB`（`FP8`）适配器会引入 **`662 ms` I/O 阻塞**，导致 `P99 TTFT` 飙升至 **`1,840 ms`**；而纯 `Round-Robin` 会让每个副本被迫遍历全部 `500` 个租户，导致 HBM L1 命中率跌至 **`68.2%`**，单 Batch 混入 **`14.2 个` 异构适配器**，使 `Segmented-BGMV` 算子耗时膨胀 **`+66.1%`（`P99 TPOT = 38.2 ms`）**。
> 3. **SA 推荐黄金架构（`Tenant+Prefix 有界一致性哈希网关 + S-LoRA/vLLM 三级分页适配器池`）**：仅用 **`16× H200`（`8` 组 `TP=2` 副本，年化 `$26.63万`）** 即可同时承载全部 **`500 个` 租户（`240 QPS`）**——通过 `c=1.25` 租户分片路由将每副本活跃租户收敛至 `~62` 个，配合每卡 **`16.6 GB` HBM L1 适配器池（`40` 槽位）** 将 **HBM L1 命中率拉升至 `96.8%`**、单 Batch 活跃适配器数压至 **`3.4 个`（`TPOT = 24.8 ms`，仅比合并底座慢 `+7.8%`）**；并通过 **`512 GB` 主机锁页 DDR5 L2 全量常驻 + 双通道 `PCIe Gen5`（`56 GB/s`）排队期异步预取** 将换入停顿隐藏至 **`1.2 ms`（`P99 TTFT = 285 ms`，`99.4%` Goodput）**，相比 Top-64 独立部署 **节省 `87.5%` GPU（年省 `$186.4万`）**！

| 核心评估指标 | 方案 A：独立合并权重实例（仅覆盖 Top-64 租户，`128× H200`） | 方案 B：无缓存磁盘按需换入 Multi-LoRA（`16× H200`） | 方案 C：无状态轮询 Multi-LoRA（无租户亲和，`20× H200`） | **方案 D（SA 推荐）：租户亲和路由 + 三级分页池（`16× H200`）** |
| :--- | :--- | :--- | :--- | :--- |
| **可同时服务租户数** | 仅 `64` 个（丢弃 `436` 个长尾租户） | `500` 个 | `500` 个 | **`500` 个（100% 全量覆盖）** |
| **所需 H200 GPU 总数** | `128 张`（若覆盖 500 租户需 `1,000 张`） | `16 张`（`TP=2 × 8`） | `20 张`（`TP=2 × 10`） | **`16 张`（`TP=2 × 8`，省 `87.5%` vs A）** |
| **每副本 HBM L1 槽位 / 命中率** | `1`（固定合并，`100%`） | `8` 槽位 / **`42.5%`** | `32` 槽位 / **`68.2%`** | **`40` 槽位（`16.6 GB/GPU`）/ `96.8%`** |
| **单 Batch 平均活跃适配器数** | `1.0` | `12.6` | `14.2` | **`3.4`（租户分片高内聚）** |
| **LoRA 分段算子 TPOT 额外开销** | `0.0%` | `+153.9%` | `+66.1%` | **`+7.8%`（`Punica/S-LoRA` 高效聚合）** |
| **P99 适配器换入停顿 / P99 TTFT** | `0 ms` / `260 ms` | `662.0 ms` / **`1,840 ms`** ❌ | `28.4 ms` / `510 ms` ⚠️ | **`1.2 ms`（异步预取）/ `285 ms` ✅** |
| **P99 TPOT / SLA 达标 Goodput** | `23.0 ms` / `82.4%` | `58.4 ms` / **`41.8%`** ❌ | `38.2 ms` / `78.5%` ⚠️ | **`24.8 ms` / `99.4%` ✅** |
| **年化 GPU 基础设施总成本** | `$2,129,920 / 年` | `$266,304 / 年` | `$332,880 / 年` | **`$266,304 / 年`（年省 `$186.4万`）** |

---

## 二、架构师五连灵魂拷问（5 High-Stakes SA Deep-Dive Q&As）

### Q1：`Llama-3.3-70B` 的一个 `r=64` LoRA 适配器到底占多少显存？如何在单张 `141 GB` H200 上切分底座、KV Cache 与 L1 LoRA 池？

在生产选型中，许多团队误以为 LoRA 只有几 MB。实际上，企业级微调为了保证推理与领域指令遵循质量，通常将 **`rank r = 64`** 同时挂载在 Transformer 每层的 **全部 `7` 个线性投影矩阵（`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`）** 上：

1. **单层 LoRA 参数量精确手算（`Llama-3.3-70B`: $L=80, d_{\text{model}}=8192, d_{\text{kv}}=1024, d_{\text{ffn}}=28672$）**：
   $$\text{Params}_{\text{layer}}(r) = 2r \cdot \Big[\underbrace{2 d_{\text{model}}}_{\text{q, o}} + \underbrace{(d_{\text{model}} + d_{\text{kv}})}_{\text{k, v}} + \underbrace{\frac{3}{2}(d_{\text{model}} + d_{\text{ffn}})}_{\text{gate, up, down}}\Big]$$
   代入 $r=64$：
   - `q_proj` + `o_proj`：$2 \times (8192 \times 64 + 64 \times 8192) = 2,097,152$
   - `k_proj` + `v_proj`：$2 \times (8192 \times 64 + 64 \times 1024) = 1,179,648$
   - `gate_proj` + `up_proj` + `down_proj`：$3 \times (8192 \times 64 + 64 \times 28672) = 7,077,888$
   - **单层合计** $= 10,354,688$ 参数；**`80` 层总计 $= 828,375,040 \approx 830.5\text{M}$ 参数**！
2. **字节体积与 `TP=2` 分片显存**：
   - `BF16`（`2 Bytes/param`）：单适配器 **`1.661 GB`**（`TP=2` 每卡 **`0.830 GB`**）；
   - `FP8`（`1 Byte/param`，与底座同精度）：单适配器 **`0.830 GB`**（`TP=2` 每卡 **`0.415 GB`**）；
   - **`500` 个适配器全集**：`FP8` 下共 **`415.0 GB`**——单卡 HBM 绝无可能全量塞下，但可 **100% 锁页常驻于单台 8 卡服务器自带的 `1,024 GB` Host DDR5 内存** 中！
3. **单卡 `141 GB H200`（`TP=2`）黄金显存切分预算**：
   - **共享底座权重（`70B FP8` / `TP=2`）**：**`35.0 GB`**
   - **HBM L1 统一分页适配器池（`40` 个 `r=64 FP8` 槽位）**：$40 \times 0.415\text{ GB} =$ **`16.6 GB`**
   - **Paged KV Cache 池（支持高并发长上下文）**：**`78.4 GB`**
   - **激活值、CUDA Graph 与通信缓冲**：**`11.0 GB`**

---

### Q2：为什么 Multi-LoRA 可以在同一个 Continuous Batch 里同时推理不同租户的请求？`S-LoRA / Punica` 的数学分解与开销边界在哪里？

传统独立部署将 LoRA 静态合并进底座权重（$W'_i = W_0 + B_i A_i$），导致不同租户无法共享同一个 Batch 的矩阵乘法。**Multi-LoRA 的核心突破在于“加法分解（Additive Decomposition）”**：

$$Y_i = X_i (W_0 + B_i A_i) = \underbrace{X_i W_0}_{\text{全 Batch 共享底座稠密 GEMM}} + \underbrace{(X_i B_i) A_i}_{\text{按租户分组的轻量级 Segmented-BGMV}}$$

1. **第一阶段（共享底座计算 $X W_0$）**：将 Batch 内所有 $B$ 个不同租户的 Token 拼成完整大矩阵 $X$，仅加载 **1 次 `70B FP8` 底座权重**，以极高 Tensor Core 利用率（MFU）完成主干计算。
2. **第二阶段（异构适配器增量 $\sum (X_i B_i) A_i$）**：通过 `Punica` 的 **Segmented Gather-Scatter BGMV（Batch Gather Matrix-Vector Multiplication）** 与 `S-LoRA` 的 **Unified Paged Memory Pool**，将属于同一租户 $i$ 的请求动态聚合并执行两次极窄矩阵乘法（$d \times r$ 与 $r \times d$）。
3. **SA 必须警惕的“异构碎片化阈值”**：
   - 当单 Batch 内的不同适配器数量 **$K_{\text{active}} \le 4$** 时，许多请求共享同一个适配器，Segmented-BGMV 可升级为高效率 Grouped GEMM，**TPOT 额外开销仅 `+7.8%`（`23.0 ms → 24.8 ms`）**；
   - 当无状态 `Round-Robin` 导致单 Batch 内混入 **$K_{\text{active}} = 14.2$ 个** 不同适配器时，每个适配器仅有 `1~2` 个 Token，完全退化为随机访存碎片与 Kernel 启动开销，**TPOT 额外开销暴增至 `+66.1%`（`38.2 ms`）**！

---

### Q3：为什么网关层的“有界负载租户+前缀一致性哈希（Bounded-Load Tenant Affinity）”能同时消灭 PCIe 换入风暴与算子碎片化？

企业 `500` 个租户的流量服从典型的 **Zipf 幂律分布（$\alpha = 1.15$）**：
- **头部 `32` 个热租户（Top 6.4%）** 贡献了 **`76.4%`** 的总请求量；
- **腰部 `128` 个温租户（Next 25.6%）** 贡献了 **`19.2%`** 的请求量；
- **长尾 `340` 个冷租户（Bottom 68.0%）** 仅占 **`4.4%`** 的请求量。

若采用 `Round-Robin`，`8~10` 个 `TP=2` 副本中的每一个都会收到全部 `500` 个租户的请求，`32~40` 个 HBM L1 槽位被长尾冷租户频繁冲刷（Cache Thrashing）。
而在 AI Gateway 部署 **有界负载一致性哈希（`Hash(Tenant_ID)`，$c=1.25$）** 后：
1. **工作集缩小 `8×`**：`500` 个租户被确定性地分片到 `8` 个 `TP=2` 副本上，每个副本只需负责 **`~62` 个主属租户**（其中活跃热/温租户仅 `~20` 个）；
2. **HBM L1 命中率从 `68.2%` 跃升至 `96.8%`**：每副本 `40` 个 HBM L1 槽位足以锁定该分片下的全部热租户与绝大多数温租户；
3. **单 Batch 活跃适配器数从 `14.2` 降至 `3.4`**：同一租户的并发请求自然汇聚到同一副本，不仅使 Prefix Cache 命中率翻倍，还将 LoRA BGMV 算子开销压回 **`+7.8%`**；
4. **热点防打爆（$c=1.25$ 溢出保护）**：当某超级大租户流量超过单副本容量的 `1.25/8` 时，自动溢出至第 `2` 个次优副本，彻底杜绝单副本过载排队。

---

### Q4：当遇到 `3.2%` 的长尾冷租户 L1 未命中时，如何利用“主机锁页 DDR5 L2 + PCIe Gen5 异步预取”将换入延迟压到 `1.2 ms`？

1. **拒绝磁盘/网络直读（Avoid Disk/NFS On-Demand Load）**：从 SSD/NFS（`2.5 GB/s`）读取 `1.66 GB` 适配器耗时 **`662 ms`**，直接击穿交互式 TTFT SLA。
2. **L2 全量锁页内存常驻（Host Pinned DDR5 Pool）**：将全部 `500` 个 `FP8` 适配器（共 **`415 GB`**）启动时一次性加载进宿主机 `1,024 GB` 内存的 `cudaHostAlloc` 锁页缓冲区（Pinned Memory）。
3. **双卡 `TP=2` 并行 `PCIe Gen5 x16` 异步预取（Async DMA Overlap）**：
   - 在 `TP=2` 切分下，每张 GPU 仅需通过各自的 `PCIe Gen5 x16` 通道（实测有效 DMA 带宽 `28 GB/s/卡`，双卡合计 **`56 GB/s`**）拉取 **`0.415 GB`** 分片；
   - 裸传输耗时：
     $$T_{\text{PCIe\_raw}} = \frac{0.415\text{ GB}}{28\text{ GB/s}} = \mathbf{14.8\text{ ms}}$$
   - **排队与分词异步重叠（Lookahead Prefetch）**：调度器在请求进入等待队列及 Tokenizer 分词阶段（平均耗时 `~13.6 ms`）即通过独立 CUDA Stream 触发 `cudaMemcpyAsync` H2D 传输，**隐藏了 `92%` 的 PCIe 传输时间**，实际暴露在关键路径上的首字停顿仅 **`1.2 ms`**！

---

### Q5：什么时候应该把某个超级大租户从 Multi-LoRA 共享池“晋升（Promote）”为独立合并权重实例（Merged Pod）？定量拐点公式是什么？

作为架构师，不应陷入“全员独立”或“全员混部”的二元对立，而应建立 **动态晋升/降级水位线（Promotion/Demotion Crossover Rule）**：

$$\text{QPS}_{\text{promote}} = \eta_{\text{target}} \times \text{QPS}_{\text{replica\_max}}$$

- 单组 `TP=2 H200` 副本在 `L_in=2,048, L_out=384` 下的满载安全吞吐约为 **`30.0 QPS`**；
- 当单一头部 VIP 租户 $i$ 的持续流量超过 **`18.5 QPS`（即占满单组 `TP=2` 副本 `> 62%` 容量）** 时：
  - 将其保留在共享池中不仅无法获得统计复用红利，反而额外付出 `+7.8%` 的 LoRA BGMV 算子税与 `16.6 GB` L1 槽位显存；
  - 此时应由控制面自动触发 $W'_i = W_0 + B_i A_i$ 离线合并，为其弹出 **专属 Merged-Weight `TP=2` Pod**（获得 `0%` 算子开销、`23.0 ms` 极致 TPOT 与物理级 SLA 隔离）；
- 反之，凡是流量 **`< 18.5 QPS` 的中长尾租户（占企业租户总数的 `98%+`）**，必须坚定收敛在 **Multi-LoRA 共享池** 中！

---

## 三、生产落地核对清单（SA Pre-Production Checklist）

- [ ] **精度对齐（Base + LoRA 统一 `FP8` / `BF16` 规范）**：确认底座采用 `FP8`（`35 GB/GPU` on `TP=2`），500 个 LoRA 适配器体积控制在 `415 GB` 以内并全量锁页常驻于宿主机 `DDR5 RAM`（`--max-cpu-loras 500`）。
- [ ] **HBM L1 槽位定容（`--max-loras 40 --max-lora-rank 64`）**：在 `vLLM / SGLang` 启动参数中预留 `40` 个 HBM L1 适配器槽位（`16.6 GB/GPU`），并将 `--max-num-batched-tokens` 与 KV Cache 水位锁定在安全区间。
- [ ] **网关层租户亲和路由**：在 `Envoy / Higress / LiteLLM` 网关启用 `Hash(x-tenant-lora-id)` 有界负载一致性哈希（$c=1.25$），严禁对多 LoRA 后端池使用随机或无状态轮询路由。
- [ ] **异步预取与晋升告警**：开启调度器队列期异步 H2D 预取，并在 Prometheus 配置单租户 `rate(lora_requests_total[5m]) > 18.5 QPS` 自动晋升独立 Merged Pod 建议告警。
