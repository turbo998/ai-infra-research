# 企业级 `128K–1M` 超长上下文推理架构：二维序列并行（`2D USP = 机内 NVLink Ulysses=8 × 跨机 RDMA ZigZag-Ring=2`）、三级分层 KV 缓存池与 `7:1 Hybrid / MLA` 定容指南（`#897`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-897-faq.en.md`)](enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-897-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#512`)**: **[打开 2D USP (Ulysses×ZigZag-Ring) 因果配对、三级 KV 卸载与 1M 显存手算 H5 沙盘](../h5/long-context-2d-usp-ulysses-zigzag-897-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-897-sizer.html](../reports/enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-897-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-897-cards.html](../reports/enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-897-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [PD 分离与跨机 KV RDMA (`#890`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq.md) · [MiniMax MFlashKV 深度解析 (`#888`)](minimax-mflashkv-model-storage-codesign-nvme-rdma-faq.md) · [三道水位线 GPU Sizer (`#893`)](enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-faq.md)

![Enterprise 128K-1M Long Context 2D USP & 3-Tier KV Offload Summary](../../assets/svg/enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-897-faq-summary.svg)

---

## 📌 核心结论速览（Executive Summary）

当企业引入 `128K–1M Tokens` 超长上下文（全仓库代码分析、百页财报尽调、长视频多模态与多轮 SWE Agent）时，传统单机张量并行（`TP=8`）会同时撞上 **“二次方注意力算力爆炸（$O(S^2)$ 导致 256K 首字延迟高达 `19.5 秒`）”** 与 **“单条请求吞掉 `42–168 GB` KV 显存”** 两堵死墙：

1. **为什么一维并行（纯 `Ulysses` 或纯顺序 `1D Ring`）在跨机超长上下文下会翻车**：
   - **纯 `DeepSpeed-Ulysses` 的死穴**：按注意力头维度执行 `All-to-All` 切分，因此并行度绝对不能超过 KV 头数（$P_{\text{Ulysses}} \le H_{kv}$）。主流 `GQA-8` 模型只有 `8` 个 KV 头，一旦跨两台服务器强开 `Ulysses=16`，系统被迫将 KV 头冗余复制 `2×`，且跨机高频 `All-to-All` 直接打满网卡！
   - **纯顺序 `1D Ring Attention` 的死穴**：因为因果注意力掩码（Causal Mask）是一个**下三角矩阵**，持有前半段序列 $C_0$ 的 GPU 只需要算 1 个三角形块，而持有末尾段 $C_3$ 的 GPU 必须算满 4 个块——导致 **前序 GPU 出现高达 `50.0%` 的算力空转气泡（Bubble）**！
2. **破局之道：二维统一序列并行（`2D USP = 机内 NVLink Ulysses=8 × 跨机 RDMA ZigZag-Ring=2`）**：
   - **内层（机内 `NVSwitch 900 GB/s`）跑 `Ulysses = 8`**：精确对齐 $H_{kv} = 8$（每卡分得 1 个完整 KV 头，**`1.0×` 零显存复制**），将机内 `All-to-All` 锁死在超高速 NVLink 域内；
   - **外层（跨机 `400G RDMA`）跑 `ZigZag-Ring = 2`**：将序列切为 4 个对称分片，**机箱 0 持有首尾配对 $\{C_0, C_3\}$（计算量 $1 + 4 = 5$ 块），机箱 1 持有中间配对 $\{C_1, C_2\}$（计算量 $2 + 3 = 5$ 块）**，实现 **`0.0%` 因果掩码气泡**，且跨机仅传递大块 KV P2P 流，100% 隐藏在 FlashAttention-3 计算背后！
3. **三级 KV 缓存池（`L1 HBM3e ↔ L2 Host Pinned DDR5 ↔ L3 RDMA/3FS/MFlashKV NVMe`）数学铁律**：
   - 从主机 `L2 Pinned DDR5` 通过 PCIe Gen5 拉回 `256K` 历史 KV 是 **$O(S)$ 线性复杂度（仅需 `96 ms`）**，而驱逐后重新跑一遍 `256K` Prefill 是 **$O(S^2)$ 二次方复杂度（需 `9,600 ms`）**——**零拷贝拉回比重新计算快整整 `100 倍`！**
   - 在 `80 QPS @ 256K` 企业代码库/财报分析负载下，采用 **`2D USP (8×2) + 7:1 Hybrid / MLA FP8 + L2 DDR5 分级缓存`**，将 `P99 TTFT` 从 `19.50 s` 压缩 **`11.82×` 至 `1.65 s`**，集群规模从 `96× H200` 压降至 **`24× H200`（省卡 `-75.0%`，3 年净省 `$5.18M`）**。

| 核心指标（`80 QPS @ 256K Tokens` 超长文档与代码库分析） | ⛔ 反模式：顺序 `1D Ring=16` 或跨机 `Ulysses=16` + `GQA-8` 无二级缓存 | ⚠️ 仅用单机 `TP=8` + 重算被驱逐会话 | ✅ 推荐架构：`2D USP (机内 Ulysses=8 × 跨机 ZigZag-Ring=2)` + `MLA/Hybrid FP8` + `L2 Pinned DDR5` | 架构收益与选型依据 |
| :--- | :--- | :--- | :--- | :--- |
| **因果下三角掩码空转气泡率** | `50.0%`（顺序分片算力极度不均） | `0%`（但无法跨机切分单条超长序列） | **`0.0%`（ZigZag 首尾对称配对：`{C0,C3}=5` vs. `{C1,C2}=5`）** | **消除 `50%` 算力空转浪费** |
| **`256K` 首字延迟 `P99 TTFT`** | `19.50 s` | `14.20 s`（多轮驱逐后重算海啸） | **`1.65 s`（双机 16 卡满负荷并行 + 通信 100% 隐藏）** | **超长首字响应提速 `11.82×`** |
| **多轮重连恢复 `256K` KV 耗时** | `9,600.0 ms`（全量 $O(S^2)$ 重算） | `9,600.0 ms` | **`96.0 ms`（PCIe Gen5 从主机 `L2 Pinned DDR5` 零拷贝拉回）** | **会话恢复提速 `100.0×`** |
| **单条 `256K` 会话 HBM KV 占用** | `42.95 GB`（`GQA-8 FP8`） | `42.95 GB` | **`9.00 GB`（`MLA FP8`）/ `5.04 GB`（`7:1 Hybrid Linear Attention`）** | **单会话 KV 显存压降 `4.77×–8.52×`** |
| **达标总卡数与 3 年总 TCO** | `96× H200`（**`$6.91M`**） | `80× H200`（`$5.76M`） | **`24× H200`（`$1.73M`）** | **立省 `72` 张 H200（`-75.0%` / `-$5.18M`）** |

---

## Q1：为什么顺序 `1D Ring Attention` 会白白浪费一半算力？`ZigZag-Ring` 首尾对称配对是怎么消除气泡的？

```mermaid
flowchart TB
    subgraph Seq["⛔ 传统顺序切分 (1D Sequential Ring): 算力严重失衡 (50% 气泡)"]
        S0["节点 0 持有前半段 [C0, C1]<br/>因因果掩码只能看过去，仅需算 1 + 2 = 3 个块<br/>(算完后空等节点 1 整整 57% 时间!)"]
        S1["节点 1 持有后半段 [C2, C3]<br/>必须关注全部前文，需算 3 + 4 = 7 个块<br/>(成为全环最慢木桶短板!)"]
    end

    subgraph Zig["✅ 对称首尾配对 (ZigZag-Ring): 算力 100% 绝对均衡 (0.0% 气泡)"]
        Z0["节点 0 (机内 Ulysses=8) 持有首尾配对 {C0, C3}<br/>计算块数 = 1 (最轻首块) + 4 (最重尾块) = 5 个块!"]
        Z1["节点 1 (机内 Ulysses=8) 持有中间配对 {C1, C2}<br/>计算块数 = 2 (次轻块) + 3 (次重块) = 5 个块!"]
        Z0 <-->|"跨机 400G RDMA P2P 环状传递 KV 块<br/>100% 隐藏在 5 块 FA-3 计算内部"| Z1
    end
```

---

## Q2：為什麼从主机 `L2 Pinned DDR5` 拉回 KV 比重新算一遍 Prefill 快 `100 倍`？三级存储层级怎么定容？

| 存储层级 | 硬件介质与单机容量 | 访问带宽 | 恢复 `256K` KV（`9.0 GB MLA`）耗时 | 复杂度阶数 | 适用会话温度与保留策略 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L1：GPU 显存池** | `8× H200 HBM3e`（`1,128 GB`） | `38.4 TB/s`（聚合） | **`0.0 ms`（常驻秒回）** | $O(1)$ | 正在活跃吐字的在线会话（水位严控 `≤ 85%`） |
| **L2：主机锁页内存池** | `Host Pinned DDR5`（`2–4 TB/机`） | `96–110 GB/s`（PCIe Gen5 双向） | **`96.0 ms`（比 `9.6s` 重算快 `100×`！）** | **$O(S)$ 线性传输** | 用户阅读/思考停顿期（`5s – 30min`）或 `<EOS_TOOL>` 工具等待期 |
| **L3：远端高速闪存池** | `3FS / WEKA / MFlashKV NVMe`（`100+ TB`） | `45–180 GB/s`（GPUDirect Storage / RDMA） | **`220–450 ms`（或 MFlashKV 零停顿预取）** | **$O(S)$ 线性传输** | 跨小时/跨天恢复的超长代码库与企业公共知识库底座 |

---

## ✅ 生产落地核对清单（SA Production Readiness Checklist）

- [ ] **机内 `Ulysses` 并行度绝对不得超过模型的 $H_{kv}$**：对 `GQA-8` 模型锁死机内 `ulysses_degree ≤ 8`，跨机维度统一交给 `ZigZag-Ring`；
- [ ] **强制开启 `ZigZag` 负载均衡切分**（vLLM / SGLang / Megatron-Core `context_parallel_strategy="zigzag"`），消除因果掩码空转气泡；
- [ ] **每台 8 卡超长上下文服务器标配 `2 TB` 主机 DDR5 内存**，并将 `512 GB–1 TB` 注册为 `LMCache / Mooncake` Pinned DRAM 二级 KV 池。
