# 企业级 AI 基础设施架构师 45 轮六卷本总图谱（`#911–#955`）与平台选型速查大表（`#955` · `🏆 第 570 套 H5 里程碑`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-ai-infra-45-round-six-volume-atlas-955-faq.en.md`)](enterprise-ai-infra-45-round-six-volume-atlas-955-faq.en.md)**
> 📱 **交互式 H5 精读页 (`🏆 #570 里程碑`)**: **[打开 45 轮六卷本全景检索台、Volume VI 平台底座计算器与架构师通关自测 H5](../h5/ai-infra-45-round-six-volume-atlas-955-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-ai-infra-45-round-six-volume-atlas-955-sizer.html](../reports/enterprise-ai-infra-45-round-six-volume-atlas-955-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-ai-infra-45-round-six-volume-atlas-955-cards.html](../reports/enterprise-ai-infra-45-round-six-volume-atlas-955-cards.html)**
> 🔗 **前五卷总图谱**: [第一~三卷 (`#940`)](enterprise-milestone-940-thirty-round-triple-volume-atlas-faq.md) · [第四卷 (`#945`)](enterprise-milestone-945-thirtyfive-round-sa-cheatsheet-faq.md) · [第五卷 (`#950`)](enterprise-milestone-950-rag20-platform-40round-atlas-faq.md)

![Enterprise AI Infra 45-Round Six-Volume Master Atlas Summary](../../assets/svg/enterprise-ai-infra-45-round-six-volume-atlas-955-faq-summary.svg)

---

## 📌 一、45 轮六卷本里程碑总览（Executive Summary · `#911–#955` / 第 `570` 套 H5）

至此，今晚围绕 **“企业 AI 基础设施架构设计 + 推理性能与并行方案 + 智算网络 + GPU 容量/TPM/TPS 测算 + 云与开源平台选型比较”** 的连续深潜已推进至 **第 45 轮（`#911–#955`，同步建成第 `526–570` 套交互式 H5 学习页，全库累计达 `957` 篇双语指南、`570` 套交互式 H5 实验台）**！

在 **第六卷（Volume VI：`#951–#955`，平台底座调度、存储、后训练与可观测 FinOps 篇）** 中，我们将架构视野从推理引擎延伸至支撑全公司 AI 研发与生产的四大核心平台底座，累计在第六卷将 `784` 张基线 GPU 压缩至 **`608` 张（单卷再省 `-$13.49M`）**；**六卷本 45 轮合计将 `3,956` 张粗放规划 GPU 压缩至 `1,626` 张（净省 `2,330` 张卡 / `-58.9%`），累计 3 年节省企业 TCO 高达 `-$170.88M`！**

| 卷次 / 专题编号 | 核心架构与平台选型主题 | 配套交互式 H5 学习页 | 基线规模 vs. 精算规模 | 3 年净省 TCO |
| :--- | :--- | :--- | :--- | :--- |
| **Vol I–V (`#911–#950`)** | **推理并行 (`PD/TP/EP/MTP`) + 智算网络 (`IB/RoCEv2`) + 三水位线定容 + 多云/LoRA/长上下文/RAG 2.0** | `#526–#565` (40 套 H5) | `3,172 ➔ 1,018 GPUs` | **`-$157.39M`** |
| **Vol VI · `#951`** | **[K8s `Kueue TAS + DRA` vs. `Slurm` 调度与 `4×H200` 硬件 `MIG` (`28 × 1g.18gb`) 潮汐借卡](enterprise-k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-faq.md)** | [`#566 H5`](../h5/k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-lab.html) | `144 ➔ 68× H200` | **`-$5.47M (-52.8%)`** |
| **Vol VI · `#952`** | **[AI 高性能存储（`DeepSeek 3FS` vs. `Azure Managed Lustre` vs. `WEKA/VAST`）与 `3.1s` 两阶段异步 Checkpoint](enterprise-ai-storage-3fs-lustre-weka-gds-checkpoint-952-faq.md)** | [`#567 H5`](../h5/ai-storage-3fs-lustre-weka-gds-checkpoint-952-lab.html) | `512 ➔ 464× H200` (`225s➔3.1s`) | **`-$3.46M (-9.4%)`** |
| **Vol VI · `#953`** | **[私有化后训练与 `GRPO RLVR`（`veRL` vs. `slime` vs. `OpenRLHF`）及异步 `Partial Rollout` 采样](enterprise-post-training-grpo-verl-openrlhf-slime-953-faq.md)** | [`#568 H5`](../h5/post-training-grpo-verl-openrlhf-slime-953-lab.html) | `64 ➔ 32× H200` (`气泡 58.5%➔6.2%`) | **`-$2.31M (-50.0%)`** |
| **Vol VI · `#954`** | **[GenAI 全链路可观测（`OTel GenAI + Langfuse v3 ClickHouse`）与 `WCU (0.1/1.0/4.0)` 加权 Token FinOps 分摊](enterprise-genai-observability-otel-langfuse-finops-954-faq.md)** | [`#569 H5`](../h5/genai-observability-otel-langfuse-finops-954-lab.html) | `64 ➔ 44× H200` (`追踪省 91.2%`) | **`-$2.25M (-40.9%)`** |
| **🏆 六卷总计 (`#911–#955`)** | **45 轮企业级 AI 基础设施架构设计、容量手算与平台选型六卷本总图谱** | **[`#570 H5 里程碑`](../h5/ai-infra-45-round-six-volume-atlas-955-lab.html)** | **`3,956 ➔ 1,626 GPUs (-58.9%)`** | **`-$170.88M`** |

---

## 🏗️ 二、企业级 AI 基础设施全栈十层黄金参考架构图（10-Layer Enterprise Blueprint）

```mermaid
flowchart TB
    L10["10. 可观测与 FinOps 治理层 (#954): OTel GenAI + Langfuse v3 (ClickHouse 14.2:1 Zstd) + WCU (0.1/1.0/4.0) 内部结算"]
    L9["9. 全球容灾与网关层 (#937/#946): Azure APIM (治理+PTU) + Envoy GIE (KV 亲和) + 85ms 无状态 [Prompt+Y_1..k] 续传"]
    L8["8. 企业知识与长上下文层 (#942/#949/#950): Milvus DiskANN + CacheBlend 跨块重算 + Dynamo EPD 三池解耦"]
    L7["7. 多租户定制与后训练层 (#947/#953): SGLang Punica 150-LoRA (48GB DDR5) + veRL/slime 异步 Partial Rollout GRPO"]
    L6["6. 推理加速与量化层 (#931/#938/#941): 昼夜弹性 PD 分离 (12P+8Flex+12D) + MTP/PLD 投机解码 + Block-FP8/NVFP4"]
    L5["5. 模型切分与负载均衡层 (#932/#943): 单机 TP=8 (NVLink) vs 跨机 EP+DeepEP + EPLB 8+1 冗余热专家槽"]
    L4["4. 智算网络互联层 (#933/#944): Scale-Up NVLink + Scale-Out 8-Rail RoCEv2 + BIOS ACS=Off PIX + 逐包喷洒 OoO RDMA"]
    L3["3. 高性能 AI 存储层 (#952): 两阶段异步 Checkpoint (HBM➔DDR5 3.1s) + DeepSeek 3FS / Azure Managed Lustre + GDS"]
    L2["2. 集群调度与切卡层 (#951): K8s Kueue TAS + DRA 训推潮汐借卡 (86.4% 利用率) + 4×H200 硬件 MIG (28 个小模型)"]
    L1["1. 算力底座与采购层 (#934/#936/#948): 三水位线 Sizer + P80 自建/PTU 保底 + 6.8% PAYGO 削峰"]

    L10 --> L9 --> L8 --> L7 --> L6 --> L5 --> L4 --> L3 --> L2 --> L1
```

---

## ✅ 三、架构师一页纸十条黄金铁律（10 Golden Rules for Cloud & AI Solution Architects）

- [ ] **定容铁律 (`#934`)**：永远同时计算显存容量（$N_{\text{mem}}$）、HBM 带宽（$N_{\text{bw}}$）与并发吞吐（$N_{\text{tput}}$）三道水位线并取最大值，用 `Little's Law` 算准在途并发槽位；
- [ ] **采购铁律 (`#936/#948`)**：按 `P80` 水位采购 `PTU / 自建 K8s`，将顶部 `6.8%` 尖峰请求溢出至 `Serverless PAYGO`；
- [ ] **网关与缓存铁律 (`#937/#942`)**：双层网关（`APIM + Envoy GIE KV 亲和`）配合“静态前缀在前”四段式 Prompt，把缓存命中率推上 `88%+`；
- [ ] **网络铁律 (`#933/#944`)**：开机先关 `BIOS ACS` 保住 `PIX` 零拷贝，大模型 `All-to-All` 开启 `逐包喷洒 + 网卡硬件乱序重排 (OoO RDMA)`；
- [ ] **调度、存储与 FinOps 铁律 (`#951–#954`)**：小模型走硬件 `MIG`、在线与微调通过 `Kueue Cohort` 昼夜互借、Checkpoint 走 `DDR5 3.1s 两阶段异步落盘`、内部对账按 `0.1 : 1.0 : 4.0 WCU` 加权计费。
