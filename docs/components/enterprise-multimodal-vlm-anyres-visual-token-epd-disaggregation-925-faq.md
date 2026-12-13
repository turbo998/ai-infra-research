# 🏆 第 `540` 套交互式 H5 里程碑：企业级多模态视觉大模型（`VLM / Video-LLM：Qwen2.5-VL / InternVL`）动态分辨率视觉 Token 手算与 `EPD` 三分离（`Encoder-Prefill-Decode：L40S ViT 池 + H100 Prefill 池 + H200 Decode 池`）精算指南（`#925`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-multimodal-vlm-anyres-visual-token-epd-disaggregation-925-faq.en.md`)](enterprise-multimodal-vlm-anyres-visual-token-epd-disaggregation-925-faq.en.md)**
> 📱 **交互式 H5 精读页 (`🏆 #540 里程碑`)**: **[打开多模态 VLM 视觉 Token 手算与 EPD 三分离 (L40S+H100+H200) 交互沙盘 H5](../h5/multimodal-vlm-anyres-epd-disaggregation-925-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-multimodal-vlm-anyres-visual-token-epd-disaggregation-925-sizer.html](../reports/enterprise-multimodal-vlm-anyres-visual-token-epd-disaggregation-925-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-multimodal-vlm-anyres-visual-token-epd-disaggregation-925-cards.html](../reports/enterprise-multimodal-vlm-anyres-visual-token-epd-disaggregation-925-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [PD 分离与 KV 带宽 (`#911`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-faq.md) · [异构 GPU 舰队分工 (`#921`)](enterprise-heterogeneous-gpu-pd-h100-b200-h200-mi325x-nixl-921-faq.md)

![Enterprise Multimodal VLM Visual Token Sizer & EPD Disaggregation Summary](../../assets/svg/enterprise-multimodal-vlm-anyres-visual-token-epd-disaggregation-925-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟读懂多模态算卡公式与 EPD 三分离）

当企业上线多模态视觉助手、UI 自动化 Agent（Computer-Use）、发票财报审核或视频理解平台（如 `Qwen2.5-VL-72B`、`InternVL-2.5`）时，如果沿用纯文本模型的 **“单体混部”甚至普通的“二阶段 PD 分离”**，依然会遭遇 **`38.4%` 的昂贵 H200 算力空转与视觉 Token 爆炸**！

1. **多模态第一定律：如何 10 秒手算任意图片与视频生成的视觉 Token 数 $N_{\text{vis}}$？**
   - 现代主流 VLM（如 `Qwen2.5-VL` 原生动态分辨率 `NaViT`）采用 **`14 × 14` 像素 Patch**，再经过 **`2 × 2` 相邻空间合并（Spatial Merger）** 送入 LLM，因此 **每 `1` 个进入大模型的视觉 Token 精确对应 `28 × 28 = 784` 个像素**！
   $$\boxed{N_{\text{vis\_image}} = \left\lceil \frac{W}{28} \right\rceil \times \left\lceil \frac{H}{28} \right\rceil, \quad N_{\text{vis\_video}} = \left\lceil \frac{T_{\text{sec}} \times \text{FPS}}{2} \right\rceil \times N_{\text{vis\_frame}}}$$
   - **震撼算例**：一张 `1920 × 1080` 高清截图会产生 $\lceil 1920/28 \rceil \times \lceil 1080/28 \rceil = 69 \times 39 = \mathbf{2,691\text{ 个视觉 Token}}$；而一张未限制分辨率的 `4K (3840 × 2160)` 手机实拍图会暴涨至 **`10,584 个视觉 Token`**（单张图就顶一篇两万字长文！）！
2. **为什么在多模态场景下，必须从“二阶段 PD 分离”升级为“三阶段 `EPD` 分离（`Encoder-Prefill-Decode`）”？**
   - 一套 `72B VLM` 由两部分组成：**前端极小的 `0.6B ViT` 视觉编码器** + **后端巨大的 `72B LLM` 语言主干**；
   - 如果把 `0.6B ViT` 和 `72B LLM` 绑在同一个 `TP=8 H200` 组里跑：当某几个请求带大图跑 ViT 编码时，因为 `0.6B` 小模型根本喂不饱 8 张 H200 的 Tensor Core，且纯文本请求在 TP 同步屏障处被迫干等图片编码，造成 **`38.4%` 的 H200 算力气泡**！
   - **破局方案（`EPD` 三池物理分离 + `SHA-256` 视觉特征缓存）**：
     - **Pool E（`8× L40S`，跑 `TP=1` 独立 `0.6B ViT` 视觉编码器 + Redis 视觉 Embedding 缓存）**：用便宜的风冷 `L40S` 单卡跑小巧的 ViT（算力利用率 `95%+`），且多轮对话针对同一张图追问时，`100%` 命中 `SHA-256` 特征缓存免重算；
     - **Pool P（`8× H100`，`TP=4` 专职 LLM Prefill）**：接收 L40S 算好的紧凑 `FP8` 视觉 Token 向量与文本一起做满载 Prefill；
     - **Pool D（`12× H200`，`TP=4` 专职 LLM Decode）**：纯享 `4.8 TB/s` 带宽丝滑生成（`P99 ITL = 11.6 ms`）；
     - 将 `P99 TTFT` 从单体混部的 `1,840 ms` 压至 **`380 ms`（快 `4.84×`）**，集群从 `64× H200`（`$4.61M`）缩至 **`8×L40S + 8×H100 + 12×H200 = 28 GPUs`（`$1.62M`，3 年净省 `$2.99M / -64.9%`）**！

| 核心评估指标（多模态 VLM 生产集群） | ⛔ 单体混部（`0.6B ViT + 72B LLM` 共跑 `TP=8 H200`） | ⚠️ 普通二阶段 PD 分离（未剥离 ViT） | ✅ **三阶段 `EPD` 分离（`8×L40S ViT + 8×H100 P + 12×H200 D`）** | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **ViT 视觉编码引发的 H200 同步气泡率** | `38.4%`（8 张 H200 围着 0.6B 小 ViT 空转） | `26.5%`（Prefill 池被 ViT 拖慢） | **`0.0%`（ViT 剥离至 `L40S TP=1` 独立满载运行）** | **彻底解放昂贵的 H100/H200** |
| **多轮追问同一张图的 ViT 重复编码率** | `100%` 每轮重算图像 | `100%` 每轮重算 | **`0.0%`（按图像 `SHA-256` 缓存投射后的 FP8 Embedding）** | **多轮图文对话省去 100% ViT 开销** |
| **`P99 TTFT` 首字延迟 & `P99 ITL` 逐词间隔** | `1,840 ms` / `48.0 ms` | `790 ms` / `11.8 ms` | **`380 ms`（快 `4.84×`） / `11.6 ms`（快 `4.14×`）** | **多模态交互体验丝滑如纯文本** |
| **集群规模与 3 年总 TCO** | `64× H200`（`$4.61M`） | `40× H200`（`$2.88M`） | **`28 GPUs`（`8×L40S + 8×H100 + 12×H200`，`$1.62M`）** | **3 年净省 `$2.99M (-64.9%)`** |

---

## 🏗️ 二、多模态 `EPD`（Encoder-Prefill-Decode）三分离与视觉特征缓存架构图

```mermaid
flowchart LR
    Img["用户上传图片 / 视频帧 + 文本提问<br/>预裁剪上限 max_pixels = 2,560 × 28 × 28"] --> Hash["网关图像 SHA-256 哈希核验<br/>检查多轮会话是否已编码过该图"]

    subgraph PoolE["第一阶段 Pool E: 专职视觉编码池 (8× L40S · TP=1)"]
        ViT["0.6B ViT + 2×2 Spatial Merger<br/>单卡 TP=1 零通信开销 · 生成 FP8 Visual Embeddings"]
        ECache["视觉 Embedding 缓存池 (Pinned DRAM / Redis)<br/>多轮追问同一张图 100% 命中跳过 ViT!"]
        ViT --> ECache
    end

    subgraph PoolP["第二阶段 Pool P: 专职 LLM Prefill 池 (8× H100 · TP=4)"]
        Prefill["72B LLM Prefill 引擎 (1,979 TFLOPS)<br/>拼接视觉 Embedding 与文本 Token 高效预填充"]
    end

    subgraph PoolD["第三阶段 Pool D: 专职 LLM Decode 池 (12× H200 · TP=4)"]
        Decode["72B LLM Decode 引擎 (4.8 TB/s HBM3e)<br/>P99 TTFT = 380ms · P99 ITL = 11.6ms · 3年净省 $2.99M"]
    end

    Hash -->|"首次新图"| ViT
    Hash -.->|"多轮追问 (命中缓存)"| ECache
    ECache -->|"RDMA 推送紧凑 FP8 视觉向量"| Prefill
    Prefill -->|"NIXL 增量 KV 传输"| Decode
```

---

## ✅ 三、生产落地核对清单（SA Pre-Production Checklist）

- [ ] **入口网关强制设置 `min_pixels` 与 `max_pixels`（如单图上限 `2,560` 视觉 Token）**，防止用户上传未压缩 `4K/8K` 原图把单次请求撑到 `10,000+` Token；
- [ ] **生产多模态集群全面实施 `EPD` 三池分离**：将 `0.4B–0.6B ViT` 剥离到 `TP=1` 的 **`L40S`** 池，严禁在 `TP=8` 的 `H200` 上跑小 ViT；
- [ ] **以图像的 `SHA-256` 哈希为 Key 缓存 ViT 投射后的 `FP8 Visual Embeddings`**，让多轮图文问答与 UI Agent 消除重复图像编码。
