# 企业级长上下文（`128K–1M`）与多模态（文档/图表/音视频）生产推理集群选型指南：`NVIDIA Dynamo EPD + Mooncake` vs. `SGLang` vs. `vLLM V1` vs. `TensorRT-LLM`（`#949`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-long-context-multimodal-cluster-selection-949-faq.en.md`)](enterprise-long-context-multimodal-cluster-selection-949-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#564`)**: **[打开多模态视觉 Token 换算、EPD 三分离异构配比与 128K–1M 集群选型交互 H5 沙盘](../h5/long-context-multimodal-cluster-selection-949-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-long-context-multimodal-cluster-selection-949-sizer.html](../reports/enterprise-long-context-multimodal-cluster-selection-949-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-long-context-multimodal-cluster-selection-949-cards.html](../reports/enterprise-long-context-multimodal-cluster-selection-949-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [多模态 VLM EPD 基础 (`#925`)](enterprise-multimodal-vlm-anyres-visual-token-epd-disaggregation-925-faq.md) · [2D USP 超长上下文 (`#922`)](enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-faq.md)

![Enterprise Long-Context & Multimodal Cluster Selection Summary](../../assets/svg/enterprise-long-context-multimodal-cluster-selection-949-faq-summary.svg)

---

## 📌 一、一页纸核心结论速览（Executive Summary）

当企业上线支持上传“百页扫描版合同/财报 PDF、高清工程CAD图纸、长视频录屏”的 **长上下文多模态智能体（`128K–1M Context Multimodal Agent`，如 `Qwen2.5-VL-72B`、`Llama-4 Maverick`、`InternVL-3`）** 时，如果直接把整個多模态模型混部在同构 `8× H200 (TP=8)` 集群上，会同时撞上三座大山：**① 只有 `0.6B` 参数的轻量视觉编码器（ViT Encoder）被迫在 `TP=8` 上切分，引发 `38.4%` 的同步屏障空转；② 50 页高分扫描图膨胀出 `64,000+` 个视觉 Token，把同卡 Decode 彻底卡死；③ 多轮对话间 `128K` KV Cache 一旦被驱逐出 HBM，重算一次耗时高达 `4.8 秒`，被迫采购 `88× H200 ($6.34M)`！**

1. **架构破局：从“PD 二分离”升级为“`EPD` 异构三分离（`Encoder-Prefill-Decode Disaggregation`：`8×L40S + 12×H100 + 12×H200`）”**：
   - **① `Encoder` 专职视觉编码池（`8× L40S`，`TP=1` 独立跑）**：把 `0.6B ViT` 从昂贵的 `H200 TP=8` 主池剥离到廉价的 `L40S` 单卡上运行（消除 `38.4%` TP 屏障气泡），并挂载 **图像 `SHA-256` 视觉 Embedding 缓存**（多轮追问同一份 PDF 合同完全免跑 ViT！）；
   - **② `Prefill` 专职长序列预填充池（`12× H100`，`2D USP = Ulysses × ZigZag-Ring`）**：利用存量 `H100` 与 `H200` 相同的 `1,979 TFLOPS` 算力，通过二维序列并行在 **`540 ms`** 内极速算完 `128K` 图文混合 Prefill；
   - **③ `Decode` 专职生成池（`12× H200` + `Mooncake L2 Host DDR5 / MFlashKV`）**：独占 `4.8 TB/s` HBM 带宽保住 `11.6 ms` `P99 ITL`；多轮闲置的 `128K` KV Cache 换出至主机 DDR5，下一轮提问时通过 `PCIe Gen5` 在 **`48 ms` 内零拷贝拉回（比 `4.8s` $O(S^2)$ 重算快 `100×`！）**，将总成本从 `88× H200 ($6.34M)` 压至 **`32 GPUs ($2.12M，3 年净省 $4.22M / -66.6%)`**！

| 评估指标（`100 QPS @ 128K` 多模态图文财报/图纸问答） | ⛔ 同构混部基线（`88× H200` 单池跑 `ViT+Prefill+Decode`） | ⚠️ 普通同构 PD 分离（未剥离 `ViT`、无二级 KV 池，`56× H200`） | ✅ 异构 `EPD` 三分离（`8×L40S + 12×H100 + 12×H200` + `2D USP` + `L2 DDR5`） | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **`0.6B ViT` 编码器 TP 同步气泡浪费** | **`38.4%`（小算子在 `TP=8` 上频繁同步）** | `38.4%`（仍在 `TP=8` P 池上跑） | **`0.0%`（剥离至 `8× L40S TP=1` + `SHA-256` 图像缓存）** | **彻底解放旗舰 H100/H200** |
| **`128K` 首字延迟 `P99 TTFT`（首轮 / 次轮恢复）** | `3,450 ms` / `4,800 ms`（驱逐后重算） | `1,120 ms` / `1,120 ms` | **`540 ms`（`2D USP`） / `48 ms`（从 `L2 DDR5` 零拷贝拉回，快 `100×`！）** | **首字提速 `6.4× ~ 100×`** |
| **流式吐字平滑度 `P99 ITL`** | `62.0 ms`（长图文 Prefill 严重阻塞） | `12.2 ms` | **`11.6 ms`（`12× H200` 专职 Decode 零干扰）** | **丝滑流式输出** |
| **硬件配置与 3 年总 TCO** | `88× H200`（**`$6.34M`**） | `56× H200`（`$4.03M`） | **`8×L40S ($0.20M) + 12×H100 ($0.72M) + 12×H200 ($0.86M) + 存储 = $2.12M`** | **3 年净省 `$4.22M (-66.6%)`** |

---

## ⚖️ 二、四大主流推理栈在“128K–1M 长上下文 + 多模态”场景选型矩阵（4-Stack Matrix）

| 评估维度 | **`NVIDIA Dynamo + Mooncake (EPD)`** | **`SGLang` (`Radix + Multi-Modal`)** | **`vLLM V1` (`Chunked + NixlConnector`)** | **`NVIDIA TensorRT-LLM`** |
| :--- | :--- | :--- | :--- | :--- |
| **`EPD`（视觉编码-预填充-解码）三分离编排** | **⭐⭐⭐⭐⭐ 原生标杆**（`NIXL` 原生支持 `L40S ➔ H100 ➔ H200` 异构张量流水线） | ⭐⭐⭐⭐（支持 PD 分离与外置视觉缓存） | ⭐⭐⭐⭐（通过 `Disaggregated Prefill` 与插件支持） | ⭐⭐⭐⭐（支持多阶段 Triton Ensemble 编排） |
| **`128K–1M` 二维序列并行（`2D USP`）与 `MLA`** | **⭐⭐⭐⭐⭐** | **⭐⭐⭐⭐⭐（DeepSeek MLA 与长序列吞吐极佳）** | ⭐⭐⭐⭐⭐（原生集成 FlashAttention-3 与 SP） | **⭐⭐⭐⭐⭐（Blackwell / Hopper Context FMHA 最快）** |
| **多模态图像/视频 Hash 级 Embedding 缓存复用** | **⭐⭐⭐⭐⭐** | **⭐⭐⭐⭐⭐（Radix 树原生支持图像 Token 前缀匹配）** | ⭐⭐⭐⭐（支持 Multimodal Prefix Caching） | ⭐⭐⭐ |
| **跨节点 `L2 Host DDR5 / NVMe` 分层 KV 卸载** | **⭐⭐⭐⭐⭐（原生整合 `Mooncake / NIXL` 零拷贝池）** | ⭐⭐⭐⭐（支持 HiCache / Mooncake 对接） | ⭐⭐⭐⭐⭐（支持 `LMCache` 与 `CacheBlend`） | ⭐⭐⭐ |
| **架构师首选适用场景** | **百卡级异构多模态长文集群（需 `L40S+H100+H200` `EPD` 精细降本）** | **高并发多轮图文 Agent 与 DeepSeek / Qwen2.5-VL 主力池** | **多模态模型品种最全（50+ VLM）、需 `CacheBlend` 文档块复用场景** | **单型号模型固定、追求单次 128K 极限最低 TTFT 的核心链路** |

---

## 💬 三、架构师灵魂拷问与步步手算（Soul-Searching Q&A & Step-by-Step Math）

### Q1：一张高分辨率财报图片或 1 分钟视频到底折算多少个视觉 Token？为什么必须在入口做“局部 ROI 裁剪 + `SHA-256` Embedding 缓存”？

1. **动态分辨率（`AnyRes / NaViT`，如 `Qwen2.5-VL`）视觉 Token 手算公式**：
   - 现代 VLM 将图像按 `14×14` Patch 切分并做 `2×2` 相邻合并，即 **每 `28 × 28 = 784` 个像素生成 `1` 个视觉 Token**：
     $$N_{\text{vis\_tok}}(H, W) = \left\lceil \frac{H}{28} \right\rceil \times \left\lceil \frac{W}{28} \right\rceil$$
   - 一页标准 A4 扫描件（`2048 × 2048`）= $74 \times 74 \approx \mathbf{5,476\text{ Tokens}}$！若用户一次上传 `20` 页 PDF 且不做空白裁剪，仅视觉部分就高达 **`109,520 Tokens`**；
   - **两招立减 `-82%` 视觉算力**：① 在 `8× L40S` 入口先用轻量版面检测剔除页眉页脚与空白背景，仅对表格/图表区域做高分 `ROI` 裁剪（每页均值压回 `1,280 Tokens`）；② 对图像字节流计算 `SHA-256`，将 `ViT` 输出的bf16/fp8 视觉特征向量缓存在 Redis/DRAM 中，用户在第 2~10 轮针对同一张图连续追问时 **100% 跳过 `ViT` 编码并直接命中 Prefill 前缀缓存**！

---

## 🏗️ 四、异构 EPD 三分离（L40S ViT + H100 2D-USP Prefill + H200 Decode + Mooncake L2）参考架构

```mermaid
flowchart LR
    Input["多模态 128K 请求 (100 QPS)<br/>PDF 扫描件 / 图表 + 长文本"] --> EPool["1. Encoder 专职视觉池 (8× L40S · TP=1)<br/>① SHA-256 图像特征缓存拦截 75% 重复图<br/>② 0.6B ViT 独立运行 (消除 38.4% TP=8 气泡!)"]

    EPool -->|"NIXL 传输紧凑视觉 Embedding"| PPool["2. Prefill 专职长文池 (12× H100 · 2D USP)<br/>机内 Ulysses=8 × 跨机 ZigZag-Ring<br/>540ms 算完 128K 图文混合 Prefill"]

    PPool ==>|"逐层 GPUDirect RDMA KV 交接"| DPool["3. Decode 专职生成池 (12× H200 · 4.8 TB/s)<br/>11.6ms 丝滑吐字 · 较 88×H200 同构池净省 $4.22M!"]

    DPool <==>|"多轮闲置 128K KV 换出 / 48ms 零拷贝拉回 (比 4.8s 重算快 100×!)"| L2["Mooncake L2 Host Pinned DDR5 / MFlashKV 池"]
```

---

## ✅ 五、上线前核对清单（Pre-Production Checklist）

- [ ] **将 `ViT` 视觉编码器从 `TP=8` 主模型进程中解耦出来（部署在 `TP=1` 的 `L40S` 或独立进程池）**，立即消除近四成的跨卡同步空转；
- [ ] **强制设定单图与单请求视觉 Token 预算上限（`min_pixels / max_pixels`）**，严禁把 4K 原图未经裁剪直接送入 `128K` 主干网络；
- [ ] **为 `≥ 64K` 多轮长会话挂载主机 `Pinned DDR5`（`Mooncake / LMCache`）二级缓存池**，用 `48 ms` 的 `PCIe Gen5` 内存拉回替代数秒级的 $O(S^2)$ 全量重算。
