# 企业级异构 GPU 集群角色分工（`B200 180GB / H200 141GB / H100 80GB / L40S 48GB / AMD MI325X 256GB`）、跨代 PD 分离混搭（`H100 Prefill → H200 Decode`）与单机 `8×MI325X` 跑 `671B MoE` 容量 TCO 精算指南（`#896`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-heterogeneous-gpu-b200-h200-h100-l40s-mi325x-pd-896-faq.en.md`)](enterprise-heterogeneous-gpu-b200-h200-h100-l40s-mi325x-pd-896-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#511`)**: **[打开五款主流 GPU 参数对比、跨代 H100→H200 PD 混搭与 MI325X 算卡 H5 沙盘](../h5/heterogeneous-gpu-b200-h200-h100-l40s-mi325x-896-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-heterogeneous-gpu-b200-h200-h100-l40s-mi325x-pd-896-sizer.html](../reports/enterprise-heterogeneous-gpu-b200-h200-h100-l40s-mi325x-pd-896-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-heterogeneous-gpu-b200-h200-h100-l40s-mi325x-pd-896-cards.html](../reports/enterprise-heterogeneous-gpu-b200-h200-h100-l40s-mi325x-pd-896-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [PD 分离与跨机 KV RDMA (`#890`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq.md) · [三道水位线 GPU Sizer (`#893`)](enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-faq.md) · [云/自建 TCO 与五大网关 (`#894`)](enterprise-ai-platform-paygo-ptu-k8s-gateway-breakthrough-radar-894-faq.md)

![Enterprise Heterogeneous GPU Fleet B200/H200/H100/L40S/MI325X & Cross-Gen PD Summary](../../assets/svg/enterprise-heterogeneous-gpu-b200-h200-h100-l40s-mi325x-pd-896-faq-summary.svg)

---

## 📌 核心结论速览（Executive Summary）

企业智算中心几乎不存在“全员清一色最新同代卡”的理想状态——机房里往往同时存有前两年买的 **`H100 80GB`、`L40S 48GB`**，以及新采购的 **`H200 141GB`、`Blackwell B200 180GB` 或 `AMD Instinct MI300X (192GB) / MI325X (256GB)`**。
如何让每一款 GPU 都精准卡在它最擅长的**物理水位线（算力、带宽、显存容量）**上，而不是让存量 `H100` 闲置吃灰或全买最贵的卡？本篇给出三大架构师黄金定容法则：

1. **核心发现一：`H100 SXM (80GB)` 与 `H200 SXM (141GB)` 的 FP8 算力完全相同（均为 `1,979 TFLOPS`）！**
   - 很多企业因为 `H100` 显存小（`80 GB`）、带宽较低（`3.35 TB/s`），在升级 `H200`（`141 GB, 4.8 TB/s`）后把存量 `H100` 降级闲置。实际上，在算力受限（Compute-Bound）的 **Prefill 阶段，`H100` 的速度与 `H200` 100% 一模一样**！
   - 采用 **`16× 存量 H100` 专跑 Prefill + `16× 新购 H200` 专跑 Decode（跨代异构 PD 分离）**，相比全买 `80× H200` 同构混部，**直接削减 `-80.0%` 的新购 H200 预算（3 年总 TCO 从 `$5.76M` 压至 `$2.24M`，立省 `$3.52M`）**，且 `P99 TTFT = 240 ms`、`P99 ITL = 11.8 ms` 丝毫无损！
2. **核心发现二：单台 8 卡 `AMD MI325X (8 × 256GB = 2,048 GB HBM3e @ 6.0 TB/s)` 可单机完整装下 `671B MoE` 并净剩 `1,055 GB` KV 显存**：
   - `8× H100 (640 GB)` 甚至装不下 `671B FP8`（`671 GB` 权重），被迫跨两台服务器承受网络通信税；`8× H200 (1,128 GB)` 装下权重后仅剩约 `288 GB` 可用 KV；而单台 **`8× MI325X (2,048 GB)`** 装下 `671B FP8` 后仍拥有 **`1,055 GB` 纯净 KV 显存池**，单节点即可承载超大并发长上下文 Decode！
3. **核心发现三：别拿 `H200` 跑小模型——把 Embedding、Reranker、OCR 版面分析、7B 代码补全与安全护栏全部卸载到 `L40S 48GB PCIe`**：
   - `L40S` 单卡 3 年 TCO 仅约 `$0.025M`（不到 `H200 $0.072M` 的 `1/3`），且无需 NVLink 和液冷改造，是企业 AI 平台“小模型伴飞层（Sidecar Tier）”的性价比之王。

| 五大主流企业 GPU 硬件规格与角色定位 | 单卡显存与类型 | 显存带宽 ($BW_{\text{HBM}}$) | FP8 / FP4 稠密算力 | 机内 Scale-Up 互连 | 3 年单卡全包 TCO | 架构师最佳分工角色（SA Role Assignment） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA L40S (PCIe 350W)** | `48 GB GDDR6` | `864 GB/s` | `733 TFLOPS (FP8)` | 无 NVLink（仅 PCIe Gen4 `64 GB/s`） | **`~$25K`** | **首选：Embedding / Reranker / VLM ViT 编码 / 7B FIM / 安全护栏**（严禁跨卡 TP） |
| **NVIDIA H100 SXM5 (700W)** | `80 GB HBM3` | `3.35 TB/s` | **`1,979 TFLOPS (FP8)`** | NVLink 4（`900 GB/s`） | `~$56K`（存量折旧更低） | **首选：PD 分离专职 Prefill 池**（算力与 H200 完全相同，利旧省大钱！） |
| **NVIDIA H200 SXM5 (700W)** | `141 GB HBM3e` | **`4.80 TB/s`** | **`1,979 TFLOPS (FP8)`** | NVLink 4（`900 GB/s`） | `~$72K` | **首选：70B/405B/671B 专职 Decode 池** 与风冷机房主力全能底座 |
| **AMD Instinct MI325X (1000W)** | **`256 GB HBM3e`** | **`6.00 TB/s`** | `2,614 TFLOPS (FP8)` | Infinity Fabric（`896 GB/s`） | `~$68K` | **首选：单机 `2,048 GB` 免跨机装 `671B MoE` / `405B` 超大 KV Decode 池** |
| **NVIDIA Blackwell B200 (1000W)** | `180–192 GB HBM3e` | **`8.00 TB/s`** | **`4,500 FP8 / 9,000 FP4`** | NVLink 5（`1,800 GB/s`） | `~$108K` | **首选：超高并发 `NVFP4` 旗舰训推工厂与 `<6ms` 极限低延迟 Decode** |

---

## Q1：为什么“16× 存量 H100 Prefill + 16× 新购 H200 Decode”能比全买 H200 省下 `$3.52M`？跨并行度（`TP=4 → TP=8`）KV 怎么零拷贝对齐？

### 一、物理算账：把每一分钱花在真正的瓶颈水线上

```mermaid
flowchart LR
    subgraph PPool["Stage-P：利旧 16× 存量 H100 (80GB · 1,979 TFLOPS FP8)"]
        P1["4 组 TP=4 实例 · 专攻 16K Prompt Prefill GEMM<br/>算力与 H200 100% 相同 (1,979 TFLOPS)<br/>无需存海量在途 Decode KV，80GB 绰绰有余!"]
    end

    subgraph Xfer["NIXL / Mooncake 非对称页表重映射"]
        X1["TP=4 (每卡 2 个 GQA KV 头) ➔ TP=8 (每卡 1 个 KV 头)<br/>GPUDirect RDMA Scatter-Gather 按头直写目标偏移"]
    end

    subgraph DPool["Stage-D：仅新购 16× H200 (141GB · 4.8 TB/s HBM3e)"]
        D1["2 组 TP=8 实例 · 专攻高并发流式 Decode<br/>4.8 TB/s 带宽 (+43%) 保 P99 ITL = 11.8 ms<br/>141 GB 大显存 (+76%) 承载全部在途会话 KV!"]
    end

    PPool --> Xfer --> DPool
```

- **同构混部反模式**：为了承载 `700 QPS @ 16K/512`，若全部采购新 `H200` 跑同池混部，需要 **`80× H200`（3 年 TCO `$5.76M`）**，且手头原有的 `16× H100` 被迫退役贬值；
- **跨代异构 PD 分离**：
  1. 将存量 **`16× H100`** 设为专职 Prefill 池（`TP=4`），因为 Prefill 算完立即释放 KV，单卡 `80 GB` 显存完全够用，而 `1,979 TFLOPS` 算力跑得和 `H200` 一样快；
  2. 仅新采购 **`16× H200`** 设为专职 Decode 池（`TP=8`），发挥 `141 GB` 大显存与 `4.8 TB/s` 高带宽优势；
  3. 借助 **`NVIDIA Dynamo NIXL` / `Mooncake`** 的 Scatter-Gather 零拷贝页表映射，将 Prefill 侧 `TP=4`（每卡持有 $8/4 = 2$ 个 KV 头）直接按 Head 切分写入 Decode 侧 `TP=8`（每卡持有 $1$ 个 KV 头）的目标显存地址，**新购 H200 数量从 `80` 张直降至 `16` 张（省 `-80.0%` 新卡 CapEx，3 年总 TCO 仅 `$2.24M`，净省 `$3.52M`）**！

---

## ✅ 生产落地核对清单（SA Production Readiness Checklist）

- [ ] **禁止在 `L40S`（无 NVLink）上开启跨卡 `TP > 2`**：`L40S` 仅靠 PCIe Gen4 互连，必须尽量以 `TP=1` 多副本 `DP` 跑 `≤14B` 模型、Embedding、Reranker 与 ViT 编码；
- [ ] **存量 `H100` 100% 转化为 PD 分离的专职 Prefill 池**：切勿将 `1,979 TFLOPS` 的 `H100` 当作过时卡淘汰，搭配 `H200 / MI325X` Decode 池实现最优 TCO；
- [ ] **跨 `TP` 异构 PD 混搭时校验 $H_{kv}$ 整除性**：确保 Prefill 侧 $TP_P$ 与 Decode 侧 $TP_D$ 均能整除模型的 $H_{kv}$（如 $H_{kv}=8$ 时支持 `TP=4 → TP=8` 零拷贝切头转发）。
