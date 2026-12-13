# 企业级 `128K–1M` 超长上下文推理架构：二维统一序列并行（`2D USP = 机内 NVLink Ulysses=8 × 跨机 RDMA ZigZag-Ring=2`）、因果气泡消除与三级分层 KV 缓存池精算指南（`#922`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-faq.en.md`)](enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#537`)**: **[打开 128K–1M 二维序列并行 (2D USP)、ZigZag 因果气泡消除与三级 KV 恢复 H5 沙盘](../h5/long-context-2d-usp-ulysses-zigzag-922-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-sizer.html](../reports/enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-cards.html](../reports/enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [四大并行与加速 (`#912`)](enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-faq.md) · [MiniMax MFlashKV 1M 协同卸载 (`minimax-mflashkv-model-storage-codesign-nvme-rdma-faq.md`)](minimax-mflashkv-model-storage-codesign-nvme-rdma-faq.md)

![Enterprise 128K-1M Long Context 2D USP & Tiered KV Summary](../../assets/svg/enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟攻克超长上下文三大难题）

当企业上线全仓库代码分析、百页招股书审核与长对话 Agent，把上下文从 `8K` 推向 **`128K–1M Tokens`** 时，单请求 Prefill 注意力计算量按二次方 $O(S^2)$ 暴涨（`256K` 的注意力计算量是 `8K` 的 **`1,024 倍`**！）。如果直接用传统的一维 `Ring Attention` 或跨机 `DeepSpeed-Ulysses`，会遭遇两大物理陷阱：

1. **陷阱一：一维顺序 `1D Ring Attention` 存在 `50.0%` 的因果下三角掩码空转气泡（Causal Bubble）！**
   - 在因果注意力（Causal Mask）中，排在最前面的文本块 $C_0$（`0–64K`）只需要看自己（计算量为 `1` 份）；而排在最后的文本块 $C_3$（`192K–256K`）必须看前面全部 $C_0, C_1, C_2, C_3$（计算量为 `4` 份）！
   - 如果按顺序把 $C_0$ 给节点 0、$C_3$ 给节点 3，**节点 0 算完 1 份活之后有 `75%` 的时间在干等节点 3，全集群平均算力空转高达 `50.0%`！**
   - **破局方案（对称首尾配对 `ZigZag-Ring`）**：将 `256K` 切成 4 段 $\{C_0, C_1, C_2, C_3\}$（计算量分别为 `1, 2, 3, 4`），让 **节点 A 拿首尾两段 $\{C_0, C_3\}$（总算力 $= 1 + 4 = \mathbf{5}$ 份）**，让 **节点 B 拿中间两段 $\{C_1, C_2\}$（总算力 $= 2 + 3 = \mathbf{5}$ 份）**！两端工作量 `100%` 严丝合缝相等，**因果气泡从 `50.0%` 直接归零（`0.0%`）**！
2. **陷阱二：跨机跑 `Ulysses = 16` 会在 `GQA-8` 模型上引发 `2×` 冗余 KV 复制与跨机 `All-to-All` 拥塞！**
   - `Ulysses` 序列并行通过按注意力头（Head）切分并执行 `All-to-All` 转置来并行长序列。但现代主流模型（如 `Llama-3.3-70B / Qwen2.5-72B`）只有 **`H_kv = 8` 个 KV 头**！如果强行跨两台机器设 `Ulysses = 16 > 8`，系统被迫把每份 KV 头复制 `2` 遍，且高频 `All-to-All` 打穿跨机网卡；
   - **黄金切分公式（二维统一序列并行 `2D USP = 机内 NVLink Ulysses=8 × 跨机 RDMA ZigZag-Ring=2`）**：
     - **机内 8 卡走 `Ulysses = 8`**：刚好对齐 `8` 个 GQA KV 头（`1.0×` 零冗余复制），且高频 `All-to-All` 100% 锁死在 `900 GB/s` 机内 NVSwitch；
     - **跨机走 `ZigZag-Ring = 2`**：大块 KV P2P 环状传输 100% 与分块 FlashAttention-3 计算重叠隐藏，将 `256K` 的 **`P99 TTFT` 从 `19.50 s` 压缩 `11.82×` 至 `1.65 s`**！
3. **多轮会话驱逐恢复：用 $O(S)$ 的 `L2 Host Pinned DDR5` 零拷贝拉回（`96 ms`）替代 $O(S^2)$ 重算（`9.60 s`，快 `100×`）**：
   - `256K` 会话在用户思考间隙换出至主机 `DDR5` 内存池，下一轮提问时通过 `PCIe Gen5 DMA`（实测 `44 GB/s`）拉回 `4.2 GB` KV 仅需 **`96.0 ms`**，比重新跑一遍 `256K` Prefill（`9,600 ms`）快 **`100.0×`**，将 `80 QPS @ 256K` 集群从 `96× H200`（`$6.91M`）缩至 **`24× H200`（`$1.73M`，3 年净省 `$5.18M / -75.0%`）**！

| 核心评估指标（`80 QPS @ 256K` 超长上下文推理） | ⛔ 一维顺序 `1D Ring` + 跨机 `Ulysses=16` + 驱逐重算 | ✅ **`2D USP (机内 Ulysses=8 × 跨机 ZigZag-Ring=2) + L2 DDR5 池`** | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- |
| **因果掩码气泡率 & GQA-8 KV 复制倍数** | `50.0%` 空转气泡 / `2.0×` KV 冗余复制 | **`0.0%` 气泡（`{C0,C3}=5` vs `{C1,C2}=5`） / `1.0×` 零复制** | **算力利用率翻倍，零冗余显存** |
| **`256K` 首字尾延迟 `P99 TTFT`** | `19.50 s` | **`1.65 s`（提速 `11.82×`）** | **让百页文档/代码库交互达到秒级** |
| **多轮会话 `256K` 缓存恢复耗时** | `9,600 ms`（$O(S^2)$ 重新计算 Prefill） | **`96.0 ms`（$O(S)$ `PCIe Gen5` 从主机 DDR5 拉回）** | **会话恢复提速 `100.0×`** |
| **集群规模与 3 年总 TCO** | `96× H200`（`$6.91M`） | **`24× H200`（`$1.73M`）** | **省卡 `72` 张（`-75.0%`），3 年净省 `$5.18M`** |

---

## 🏗️ 二、二维序列并行（`2D USP`）对称 `ZigZag` 配对与三级 KV 池架构图

```mermaid
flowchart TB
    Doc["256K 超长输入序列: 对称切分为 4 个 64K 块<br/>计算权重: C0 = 1份 · C1 = 2份 · C2 = 3份 · C3 = 4份"] --> ZigZag["跨机对称 ZigZag-Ring=2 负载均衡配对<br/>消除 50% 因果下三角掩码空转气泡!"]

    ZigZag -->|"首尾配对: {C0(1) + C3(4)} = 5份算力"| Node0["Node 0 (8× H200 · 机内 NVLink Ulysses=8)<br/>8 卡精确对齐 GQA-8 的 8 个 KV 头 (1.0× 零复制)<br/>机内 All-to-All 走 900 GB/s NVSwitch"]
    ZigZag -->|"中间配对: {C1(2) + C2(3)} = 5份算力"| Node1["Node 1 (8× H200 · 机内 NVLink Ulysses=8)<br/>与 Node 0 计算耗时 100% 相等 (0.0% 气泡!)"]

    Node0 <-->|"400G RoCEv2 GPUDirect RDMA<br/>分块 KV P2P 环状传输与计算 100% 重叠"| Node1

    Node0 <-->|"PCIe Gen5 Zero-Copy DMA (44 GB/s)<br/>256K KV (4.2GB) 仅需 96ms 极速恢复 (比 9.6s 重算快 100×!)"| DDR5["L2 主机 Pinned DDR5 内存池 (1.5 TB/Node) + L3 NVMe GDS"]
```

---

## ✅ 三、生产落地核对清单（SA Pre-Production Checklist）

- [ ] **严格遵守 `Ulysses 度 <= 模型 GQA KV 头数 (H_kv)` 铁律**：在 `GQA-8` 模型上将 `Ulysses` 锁死在机内 `<= 8`，绝不跨机强开 `Ulysses = 16`；
- [ ] **跨节点序列并行必须启用对称首尾配对（`ZigZag / Striped Ring Attention`）**，将因果掩码的 `50%` 负载不均彻底清零；
- [ ] **超长上下文（`>= 64K`）集群强制挂载 `L2 Host Pinned DDR5` KV 缓存池（`Mooncake / LMCache`）**，用毫秒级线性 `PCIe DMA` 拷贝取代秒级二次方重算。
