# 企业级多模态视觉大模型（`VLM / Video-RAG`）三阶段异构解耦架构指南：`公有云 Vision API` vs. `同池混部 VLM` vs. `E-P-D（8×L40S ViT 编码 + SHA-256 视觉缓存 + 24×H200 PD 分离）`容量手算（`#753`）

> **Language / 语言**: **简体中文** | [English](./enterprise-multimodal-vlm-epd-disaggregation-visual-cache-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/multimodal-vlm-epd-disaggregation-visual-cache-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-multimodal-vlm-epd-disaggregation-visual-cache-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-multimodal-vlm-epd-disaggregation-visual-cache-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_multimodal_vlm_epd_disaggregation_visual_cache_sizer/run.py)

![Enterprise Multimodal VLM 3-Stage E-P-D Disaggregation & Visual Cache Sizer Summary](../../assets/svg/enterprise-multimodal-vlm-epd-disaggregation-visual-cache-sizer-faq-summary.svg)

---

## 📌 一、3 分钟核心结论卡片（Executive Summary for Cloud & AI Solution Architects）

当企业建设统一多模态理解底座（覆盖财报图表问答、电商商品图审核、保险理赔单据核验与工业巡检截图诊断：峰值 `180 QPS`，每请求平均包含 `4` 张高清图像 + `2,048` 文本 Tokens，平均输出 `380` Tokens，SLA：$\text{P99 TTFT} \le 450\text{ ms}$ 且 $\text{P99 ITL} \le 18.0\text{ ms}$）时，为什么直接把 `Qwen2.5-VL-72B / Llama-3.2-90B-Vision` 按同池混部部署在 `H200` 上会导致严重的算力错配与流式卡顿？

1. **多模态 VLM 内部的“三重硬件特征割裂（Encode vs. Prefill vs. Decode）”**：
   - **第一阶段 `Stage-E`（`ViT` 视觉编码器：参数仅 `0.6B–1.2B`，纯算力密集，零 `KV Cache` 显存需求）**：如果把 `0.6B` 的 `ViT` 与 `72B` 的 LLM 绑在同一个 `H200 TP=4` 进程里运行，不仅用昂贵的 `141GB HBM3e` 显卡去跑只需 `2GB` 显存的小视觉网（**大炮打蚊子**），而且 `ViT` 的小矩阵被强行切分成 `TP=4` 会因高频跨卡同步损失 `45%` 效率，同时把同卡正在进行的 LLM Decode 阻塞 **`145 ms`（导致 `P99 ITL` 飙升至 `78.5 ms` ❌）**！
   - **第二阶段 `Stage-P`（多模态融合 Prefill：高算力 + 视觉前缀缓存）** 与 **第三阶段 `Stage-D`（文本自回归 Decode：高 HBM 带宽受限）**。
2. **破局黄金架构：三阶段 `E-P-D`（Encode-Prefill-Decode）异构硬件解耦 + `2×2` 视觉 Token 合并 + `Image SHA-256` 视觉特征与 Prefix KV 双级缓存！**
   - **Stage-E（`8× NVIDIA L40S 48GB GDDR6` · 单卡独立 `TP=1`）**：用单价仅为 `H200` **`32%`** 的算力卡专门执行 GPU `nvJPEG` 解码、`ViT` 视觉编码与 `2×2 MLP Merger`（将 `4` 张高清图的视觉 Token 从 `10,240` 压缩 `4×` 至 **`2,560 Tokens`**，保留 `98.8%` OCR/图表精度）；
   - **`Image SHA-256` 视觉缓存（命中率 `82.0%`）**：企业多模态场景中，用户往往对同一份合同、财报或商品图连续发起 `4~6` 轮追问；按图片字节流计算 `SHA-256` 哈希后直接命中已算好的视觉 Embedding 与 `Stage-P` 视觉 `Prefix KV`，**后续追问 `100%` 跳过 `ViT` 编码与视觉 Prefill**！
   - **Stage-P（`10× H200`）+ Stage-D（`14× H200`）**：通过 `RDMA` 接收紧凑视觉特征完成融合推理；
   - **端到端收益**：将 `H200` 用量从同池混部的 `88× H200` 骤降至 **`24× H200`（另配 `8× L40S`，H200 卡数削减 `-72.7%`）**，`P99 TTFT` 从 `1,890 ms` 压至 **`350 ms`（提速 `5.40×`）**，`P99 ITL` 从 `78.5 ms` 压至 **`13.5 ms`（提速 `5.81×`）**，3 年总 TCO 从混部的 `$574.1万`（或公有云 Vision API 的 `$684.0万`）压至 **`$1,738,272`（3 年净省 `$400.3万–$510.2万 / -69.7%~-74.6%`）**！

```mermaid
flowchart LR
    Img["180 QPS 多模态请求\n(4 张高清图 + 2,048 文本词)"] --> Hash{"Image SHA-256\n视觉缓存命中? (82%)"}
    Hash -->|"18% 首次新图片"| StageE["Stage-E 视觉编码池: 8× L40S (TP=1)\n• GPU nvJPEG + 0.6B ViT 零通信并行\n• 2×2 Token 池化 (10,240 -> 2,560 Tok)"]
    Hash -->|"82% 多轮追问同图 (0ms 跳过 ViT!)"| StageP["Stage-P 多模态 Prefill 池: 10× H200\n• Envoy GIE 路由复用已缓存图像 Prefix KV"]
    StageE -->|"RDMA 推送 FP8 视觉特征"| StageP
    StageP -->|"逐层 RDMA 推送增量 KV"| StageD["Stage-D 文本流式解码池: 14× H200\n• 零 ViT 抢占干扰 · P99 ITL 稳在 13.5ms\n(88×H200 -> 8×L40S+24×H200 · 3年省 $400万+)"]
```

---

## 🔍 二、架构师灵魂拷问 Q&A（视觉 Token 手算公式与 `E-P-D` 异构配比推导）

### Q1：给定图片分辨率 $H \times W$ 与动态切片策略（`AnyRes / NaViT`），架构师如何精确手算单张图片产生的视觉 Token 数 $N_{\text{vis}}$？

在现代多模态大模型（如 `Qwen2.5-VL`、`InternVL-2.5`、`Llama-3.2-Vision`）中，图像按 Patch 大小 $p \times p$（通常 $p = 14$）切块，并通过相邻 $m \times m$（通常 $m = 2$，即 $2 \times 2 = 4$ 合 1）的 `MLP PixelUnshuffle / Merger` 降采样：
$$N_{\text{vis\_per\_img}} = \left\lceil \frac{H}{p \cdot m} \right\rceil \times \left\lceil \frac{W}{p \cdot m} \right\rceil = \left\lceil \frac{H}{28} \right\rceil \times \left\lceil \frac{W}{28} \right\rceil$$

| 典型输入图像类型与分辨率 | 原始 $14\times 14$ Patch 数 (未池化) | 经 `2×2 Merger` 池化后视觉 Token 数 | `4` 张图总视觉 Token 数 | 开启 `SHA-256` 缓存 (`h=82%`) 后等效新增计算词 |
| :--- | :---: | :---: | :---: | :---: |
| **1. 标准商品图 / 手机拍照 (`1008 × 1008`)** | `5,184 Patches` | `1,296 Tokens / 图` | `5,184 Tokens` | **`933 Tokens / req` (`-82.0%`)** |
| **2. 高清 A4 合同 / 财报扫描页 (`1568 × 1120`)** | `8,960 Patches` | `2,240 Tokens / 图` | `8,960 Tokens` | **`1,613 Tokens / req` (`-82.0%`)** |
| **3. 4K 工程图纸 / 医疗切片 (`2240 × 2240`)** | `25,600 Patches` | `6,400 Tokens / 图` | `25,600 Tokens` | **`4,608 Tokens / req` (`-82.0%`)** |

---

### Q2：为什么 `Stage-E`（`ViT` 视觉编码）用 `NVIDIA L40S (48GB GDDR6)` 单卡 `TP=1` 比用 `H200 (141GB HBM3e)` 跑 `TP=4` 性价比高出 `3.8 倍`？

1. **显存与带宽错配**：`0.6B–1.2B` 的 `ViT` 编码器权重在 `FP8/BF16` 下仅占 **`1.2–2.4 GB` 显存**，且它是**无状态前向计算（不产生跨步驻留的 `KV Cache`）**。用单卡 `141 GB HBM3e` 的 `H200` 跑 `ViT`，有 **`98%` 的昂贵 HBM 容量与带宽处于闲置浪费状态**！
2. **并行效率对比**：`L40S` 具备高达 `366 TFLOPS (BF16) / 733 TFLOPS (FP8)` 的密集算力，且 3 年单卡 TCO（`~$21,552`）仅为 `H200`（`~$65,244`）的 **`33.0%`**。在 `L40S` 上以 **`TP=1`（零跨卡通信）** 独立运行 `ViT`，不仅单美元视觉编码吞吐比 `H200 TP=4` 高出 **`3.82×`**，更彻底消除了 `ViT` 对 `H200` LLM 解码池的周期性算力抢占！

---

## 📊 三、`180 QPS` 企业多模态 VLM 平台四种架构方案 3 年 TCO 决算矩阵

| 评估维度 | 方案 1：公有云多模态 API<br>(`GPT-4o / Gemini Vision API`) | 方案 2：自建同池混部 VLM<br>(`88× H200` · 未池化 · 无图像缓存) | 方案 3：自建二阶段 `PD 分离`<br>(`52× H200` · ViT 仍混在 P 池) | 方案 4（`#753` 推荐）：三阶段 `E-P-D` 异构解耦<br>**(`8× L40S Stage-E` + `24× H200 PD` + `SHA-256` 缓存)** |
| :--- | :---: | :---: | :---: | :---: |
| **硬件配置与异构分工** | 云端 PAYGO | `88× H200` (`TP=4` 全混部) | `24P + 28D = 52× H200` | **`8× L40S (ViT) + 10P H200 + 14D H200`** |
| **每请求实际计算视觉 Token** | `5,120 Tok` | `10,240 Tok` ❌ *(未合并)* | `2,560 Tok` *(每轮重算)* | **`461 Tok` ✅（`2×2` 池化 + `82% SHA-256` 缓存命中）** |
| **`P99 TTFT` 首字延迟 (`≤450ms`)** | `720.0 ms` ❌ | `1,890.0 ms` ❌ | `510.0 ms` ⚠️ | **`350.0 ms` ✅（比同池混部快 `5.40×`）** |
| **`P99 ITL` 步间延迟 (`≤18ms`)** | `24.0 ms` | **`78.5 ms` ❌** *(被 ViT 阻塞)* | `15.2 ms` ✅ | **`13.5 ms` ✅（提速 `5.81×` · 丝滑流式输出）** |
| **多模态图表/OCR 准确率 (`DocVQA`)** | `95.2%` | `94.8%` | `94.6%` | **`94.7%`（无损保留高清细节）** |
| **双 SLA 达标有效吞吐 (`Goodput`)** | `68.0%` | `42.6%` ❌ | `91.5%` | **`99.5%` ✅ (`+56.9 pts`)** |
| **3 年全栈总成本 (`3-Year TCO`)** | `$6,840,000` | `$5,741,472` | `$3,392,688` | **`$1,738,272`（比混部净省 `$400.3万` · 比云API省 `$510.2万`）** |
| **单千张多模态图像问答总成本** | `$1.00 / 1K 图` | `$0.84 / 1K 图` | `$0.50 / 1K 图` | **`$0.25 / 1K 图`（成本降低 `3.36×–4.00×`）** |

---

## ✅ 四、生产落地核对清单（Pre-Production Checklist）

- [ ] **物理拆分 `Stage-E`（`L40S TP=1` 视觉编码器）与 `Stage-P/D`（`H200` 语言模型池）**：严禁让 `0.6B` 的 `ViT` 图像预处理中断 `72B` 语言模型的流式 Decode 步。
- [ ] **开启基于图片原始字节 `SHA-256` 的双层缓存（`Visual Embedding Cache + Multimodal Prefix KV Cache`）**：确保多轮追问同一张图片时零重复 `ViT` 计算。
- [ ] **启用 `2×2 PixelUnshuffle / MLP Merger` 与按文档版面复杂度动态分辨率路由**：普通拍照限 `1008×1008`，密集财务报表局部裁剪放大。
