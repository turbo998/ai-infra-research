# 🏆 第 `920` 篇全栈里程碑（全库 `922` 篇双语深度指南 · 第 `535` 套交互式 H5）：云与 AI 解决方案架构师（Cloud & AI SA）“四大核心支柱（PD 分离与并行 × 智算高速网络 × 三道水位线与 TPM/TPS 算卡 × 云/网关选型与每日突破）”10 轮联立精算总图谱（`#911–#920`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-milestone-920-four-pillar-master-workbench-faq.en.md`)](enterprise-milestone-920-four-pillar-master-workbench-faq.en.md)**
> 📱 **交互式 H5 精读页 (`🏆 #535 里程碑总工作台`)**: **[打开四大核心支柱 6 步端到端联立算卡与选型总工作台 H5](../h5/milestone-920-four-pillar-master-workbench-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-milestone-920-four-pillar-master-workbench-sizer.html](../reports/enterprise-milestone-920-four-pillar-master-workbench-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-milestone-920-four-pillar-master-workbench-cards.html](../reports/enterprise-milestone-920-four-pillar-master-workbench-cards.html)**
> 🔗 **关联里程碑 (Related Milestones)**: [第 `#910` 篇业务×底座总图谱](enterprise-milestone-910-twenty-round-app-infra-atlas-faq.md) · [第 `#900` 篇首席架构师圣经](enterprise-milestone-900-chief-sa-four-pillar-master-bible-faq.md) · [6 册 H5 Academy](../h5-academy/index.html)

![Milestone #920 Cloud & AI SA Four-Pillar Master Workbench Summary](../../assets/svg/enterprise-milestone-920-four-pillar-master-workbench-faq-summary.svg)

---

## 📌 一、里程碑总览（Executive Summary · 全库 `922` 篇双语指南 & 第 `535` 座交互式 H5 实验室）

本篇标志着 `turbo998/ai-infra-research` 知识库正式达成 **第 `#920` 篇核心组件选型指南（全库共 `922` 篇中英双语深度指南、第 `535` 套零外部依赖交互式 H5 精读页、`1,829` 套独立 Sizer/7-Card 评测卡与 `926` 套可复核 Python 定量模型）**！

在本轮 **10 篇深度专题（`#911–#920` · H5 `#526–#535`）** 中，我们严格面向企业 **Cloud & AI Solution Architect**，将分散在推理引擎、高速网络、容量测算与云经济学中的核心决策凝聚为一条 **“6 步可手算、可交互验证的端到端架构设计流水线”**，将 9 大典型企业底座的总规模从 **`788 张 GPU`（`$57.48M`）** 压缩至 **`256 张 GPU`（`$17.35M`）**，累计释放 **`532 张 GPU`（`-67.5%`）**，3 年净省 **`-$40.13M`**！

---

## 🧭 二、架构师客户汇报前必背的“六步手算闭环流水线（The 6-Step SA Sizing Pipeline）”

```mermaid
flowchart TB
    S1["Step 1: 指标与并发换算 (#915 · #530 H5)<br/>• 单流 TPS = 1000 / TPOT   |   系统总 TPM = 60 × QPS × (S_in + S_out)<br/>• 云端 PTU 等效 TPM = 60 × QPS × [S_in(1 - 0.5 r_hit) + 4 × S_out]<br/>• Little's Law 驻留并发: E2EL = TTFT + TPOT×(S_out-1) ➔ B_active = QPS × E2EL"] --> S2

    S2["Step 2: 三道水位线算卡 (#914 · #529 H5)<br/>• N_GPU = max(N_VRAM, N_BW, N_Compute)<br/>• 区分 MHA (2,621KB/tok) vs GQA-8 (163.8KB/tok) vs DeepSeek MLA (35.1KB/tok)<br/>• MoE 铁律: 显存水位用总参数 (671B)，单步带宽与算力用激活参数 (37B)"] --> S3

    S3["Step 3: 并行切分与推理加速 (#912 & #919 · #527 & #534 H5)<br/>• TP 严禁跨出机内 NVLink (TP<=8)；Dense 扩并发用 DP，MoE 用 Attention DP × Expert EP (DeepEP)<br/>• 两大拐点: Batch>24 选原生 Block-FP8/NVFP4 (胜 W4A16)；Batch<=48 开 MTP/EAGLE-3<br/>• 推理模型 (<think>): 65/25/10 难度路由 (/no_think) + 85% 预算处 Logit </think> 软闭合"] --> S4

    S4["Step 4: PD 分离与跨机 KV 带宽 (#911 · #526 H5)<br/>• 边界: <=16 GPU 或无 RDMA 用共池 Chunked Prefill；>=16 GPU & Input>=4K 必选 PD 分离<br/>• KV 带宽: BW_RDMA = QPS × S_in × (1 - r_hit) × BytesPerTok (配合 Dynamo/Mooncake)"] --> S5

    S5["Step 5: 智算高速互联网络 (#913 · #528 H5)<br/>• Scale-Up (900~1800 GB/s NVLink) vs Scale-Out (50~100 GB/s IB/RoCEv2, 差 18×)<br/>• 必关 BIOS PCIe ACS 恢复 46.8 GB/s GPUDirect RDMA busbw；ECN(150KB)<<PFC(1250KB)<br/>• 采用两层 Rail-Optimized + NCCL PXN (88.5% Leaf 1跳闭环，省 46.9% 网络 BOM)"] --> S6

    S6["Step 6: 云/自建 TCO 拐点、AI Gateway 与 2026 突破栈 (#916, #917 & #918)<br/>• 计入 $0.96M SRE 与 4.2× 峰均比: <26% 选 PAYGO · 26~58% 选 PTU · >58% & >4.6B/月自建 K8s<br/>• P80 基荷 + 顶部 6.8% 溢出 PAYGO + 夜间潮汐回填 + APIM/Envoy GIE + 双门禁语义缓存"]
```

---

## 📊 三、本轮 10 大核心专题（`#911–#920`）全景导航与量化收益总表

| 编号 | 核心架构决策域与专题名称 | 关键手算抓手与核心结论 | 基线规模 ➔ 优化后规模 | 3 年净省 TCO | 交互式 H5 精读页 & 指南入口 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`#911`** | **PD 分离 vs. 共池混部边界、跨机 KV RDMA 带宽手算与 Dynamo/Mooncake 选型** | `<=16` 卡混部 vs `>=16` 卡 PD 分离；`75%` 前缀命中将跨机 KV 压至 `0.655 GB`（`14.6ms`），`P99 ITL` 压至 **`11.8ms`（快 `11.19×`）** | `80× H200` ➔ **`32 GPUs` (`12P+20D`)** | **`-$3.46M` (`-60.0%`)** | [📱 #526 H5](../h5/pd-disaggregation-kv-rdma-dynamo-mooncake-911-lab.html) · [中文 FAQ](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-faq.md) |
| **`#912`** | **Dense (`70B/405B`) 与 MoE (`671B`) 四大并行 (`TP/PP/DP/EP`) 与推理加速黄金矩阵** | `TP<=8` 锁死机内 NVLink；MoE 采用 `Attention DP × Expert EP (DeepEP)` 提速 **`4.48×` (`1,880 tok/s`)**；确立 `B=24 / B=48` 两大拐点 | `96× H200` ➔ **`32× H200`** | **`-$4.61M` (`-66.7%`)** | [📱 #527 H5](../h5/dense-moe-tp-pp-dp-ep-parallelism-912-lab.html) · [中文 FAQ](enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-faq.md) |
| **`#913`** | **智算网络：Scale-Up (`NVLink`) vs. Scale-Out (`IB/RoCEv2`)、`GPUDirect`、`DCQCN` 与 `busbw`** | 关闭 `BIOS PCIe ACS` 将 `400G busbw` 从 `12.8` 提至 **`46.8 GB/s (3.66×)`**；`ECN(150KB) << PFC(1250KB)`；两层轨优化 + PXN 省 `46.9%` BOM | 解救 `48` 张阻塞卡 + 省 `$1.50M` BOM | **`-$4.96M`** | [📱 #528 H5](../h5/nvlink-ib-rocev2-gpudirect-dcqcn-913-lab.html) · [中文 FAQ](enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-faq.md) |
| **`#914`** | **GPU 容量估算（Sizer）“三道水位线”手算圣经（显存 + 带宽 + 算力 Roofline）** | `N_GPU = max(N_VRAM=24, N_BW=4, N_Comp=28)`；`MLA` (`35.1KB/tok`) 较 `MHA` 省 **`74.6×`**；`TP=4` 达成 `9.4ms` TPOT | `88× H200` ➔ **`28× H200`** | **`-$4.32M` (`-68.2%`)** | [📱 #529 H5](../h5/gpu-capacity-three-watermarks-roofline-914-lab.html) · [中文 FAQ](enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq.md) |
| **`#915`** | **🏆 第 `530` 套 H5 里程碑：`TPM / TPS / PTU` 换算、`Little's Law` 并发与五大场景 SLA** | 打通单流 TPS、总 TPM、云端 `4×` 输出权重 PTU 与 **`B_active = QPS × E2EL`**；`88%` HBM 门禁将 `Goodput` 提至 **`99.6%` (`$0.024/1M`)** | `72× H200` ➔ **`28× H200`** | **`-$3.16M` (`-61.1%`)** | [🏆 #530 H5](../h5/tpm-tps-ptu-littles-law-sla-915-lab.html) · [中文 FAQ](enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-faq.md) |
| **`#916`** | **`Serverless PAYGO` vs. `预留 PTU` vs. `自建 K8s` 全口径 TCO 拐点与混合削峰** | 计入 `$0.96M` SRE 与 `4.2×` 峰均比，确立 **`26%` 与 `58%` 拐点**；`24×H200` 基荷 + 顶部 `6.8%` 溢出 PAYGO + 夜间回填 (`91.4%` 利用率) | `64× H200` ➔ **`24× H200` + 溢出** | **`-$3.24M` (`-58.7%`)** | [📱 #531 H5](../h5/paygo-ptu-self-hosted-k8s-tco-916-lab.html) · [中文 FAQ](enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-faq.md) |
| **`#917`** | **企业级统一 AI Gateway 横评（`APIM / Envoy GIE / LiteLLM / Kong / Higress`）** | `Envoy GIE` 将多副本 Prefix 命中率从 `21.5%` 提至 **`88.2%`**（`+0.8ms` 抖动）；`2×L40S` 双门禁语义缓存拦截 `28%` 流量（`0%` 串味） | `64× H200` ➔ **`28× H200 + 2× L40S`** | **`-$2.55M` (`-55.3%`)** | [📱 #532 H5](../h5/ai-gateway-apim-envoy-gie-litellm-917-lab.html) · [中文 FAQ](enterprise-ai-gateway-apim-envoy-gie-litellm-kong-higress-917-faq.md) |
| **`#918`** | **2026 每日最新 AI Infra 六大能力突破追踪雷达与升级 ROI** | 纯软件升级（`vLLM V1/SGLang <0.18ms` 异步调度 + `GIE` + `Dynamo PD`）立省 `55%+` 算力；叠加 `DeepEP/NVFP4/MFlashKV` 提效 `3.56×` | `128× H200` ➔ **`36 GPUs`** | **`-$6.63M` (`-71.9%`)** | [📱 #533 H5](../h5/ai-infra-daily-breakthrough-radar-918-lab.html) · [中文 FAQ](enterprise-ai-infra-daily-breakthrough-radar-2026-918-faq.md) |
| **`#919`** | **推理模型（`<think>`）容量爆炸、`65/25/10` 难度路由、Logit 软收敛与原生 `MTP`** | `65%` 简单请求走 `/no_think`（输出压至 `635` 词 `-77.3%`）+ Logit `</think>` 软闭合（`0%` 空白率）+ 原生 `MTP`（`5.8ms` TPOT） | `128× H200` ➔ **`28× H200`** | **`-$7.20M` (`-78.1%`)** | [📱 #534 H5](../h5/reasoning-llm-cot-budget-mtp-919-lab.html) · [中文 FAQ](enterprise-reasoning-llm-cot-budget-tiered-routing-mtp-919-faq.md) |
| **🏆 合计** | **今晚 10 轮四大核心支柱全栈统合（`#911–#920` · 第 `#535` 套 H5 里程碑）** | **99.6% SLA Goodput · 全链路可手算、可交互验证** | **`788 GPUs` ➔ `256 GPUs`** | **`-$40.13M` (`-67.5%` 卡数)** | [🏆 #535 总工作台 H5](../h5/milestone-920-four-pillar-master-workbench-lab.html) |

---

## ✅ 四、首席架构师终极核对十条军规（The 10 Commandments for AI Infra SAs）

1. **绝不拿模型参数字节直接除以 80GB 买卡**：永远先算 `B_active = QPS × E2EL`，再求 $\max(N_{\text{VRAM}}, N_{\text{BW}}, N_{\text{Compute}})$；
2. **MoE 双参数铁律**：显存水位用总参数（`671B`），单步 Decode 带宽与算力用激活参数（`37B`）；
3. **TP 锁死机内 NVLink（`TP <= 8`）**：跨机扩展 Dense 用 `DP`（或 `PP`），跨机扩展 MoE 必用 `Attention DP × Expert EP (DeepEP + EPLB)`；
4. **`16` 卡与 `4K` 输入是 PD 分离分水岭**：`<= 16` 卡用共池 `Chunked Prefill`，`>= 16` 卡且有 RDMA 必上 `Dynamo / Mooncake` PD 分离；
5. **两大 Batch 拐点**：并发 `Batch > 24` 选硬件原生 `Block-FP8 / NVFP4`（弃用 `W4A16`）；并发 `Batch > 48` 自动关断投机解码（`MTP / EAGLE-3`）；
6. **网络上线先查 `BIOS PCIe ACS = Off`**：确保 `nccl-tests` `All-Reduce busbw = algbw × 2(N-1)/N >= 45.0 GB/s`，交换机严守 `ECN K_min << PFC XOFF`；
7. **推理集群前严禁裸跑 Round-Robin 轮询**：必须部署 `Envoy AI Gateway (K8s GIE)` 将多副本 Prefix Cache 命中率锁定在 `85%+`；
8. **语义缓存必上“向量余弦 + 数字/日期/单号正则”双门禁**：消灭跨年份/跨单号张冠李戴幻觉；
9. **推理模型（`<think>`）严禁用 `max_tokens` 硬截断**：实施 `65/25/10` 难度分流（`/no_think`）+ `85%` 预算处 Logit `</think>` 软闭合；
10. **FinOps 严禁按 100% 峰值买断**：遵循 `26% / 58%` 拐点，用 `P80` 基荷（PTU 或自建 K8s + 夜间潮汐回填）配合顶部 `6.8%` 脉冲自动溢出 `PAYGO`。
