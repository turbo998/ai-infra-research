# 🏆 第 672 篇重大里程碑：云与 AI 解决方案架构师（Cloud & AI SA）50 轮（`#623–#672`）四大核心支柱全景收官总控台（统合全库 `674` 篇双语深度指南、`285` 套交互式 H5 与 `680` 套定量模型）

> **阅读指南（3 分钟看懂 50 轮四大支柱核心结论，10 分钟用统一总控沙盘完成全栈容量与 TCO 拍板）**
> - **交互式 H5 精读页**：[打开 `milestone-672-sa-50round-four-pillar-master-workbench-lab.html`](../h5/milestone-672-sa-50round-four-pillar-master-workbench-lab.html)
> - **交互式容量计算器（Sizer）**：[打开 `enterprise-milestone-672-sa-50round-four-pillar-master-workbench-sizer.html`](../reports/enterprise-milestone-672-sa-50round-four-pillar-master-workbench-sizer.html)
> - **7-Card 4:5 视觉评测报告**：[打开 `enterprise-milestone-672-sa-50round-four-pillar-master-workbench-cards.html`](../reports/enterprise-milestone-672-sa-50round-four-pillar-master-workbench-cards.html)
> - **English Version**: [Read the English Guide (`#672`)](./enterprise-milestone-672-sa-50round-four-pillar-master-workbench-faq.en.md)

![Milestone #672 50-Round Four-Pillar Master Workbench Summary](../../assets/svg/enterprise-milestone-672-sa-50round-four-pillar-master-workbench-faq-summary.svg)

---

## 一、执行摘要与 50 轮全景核心结论（3 分钟速览）

本篇 **`#672` 重大里程碑** 标志着从 `#623` 至 `#672` 连续 **50 轮架构师实战深潜** 的完整闭环，统合仓库内全部 **`674` 篇中英双语架构选型指南（`#001–#672` + 2 篇旗舰架构报告）、`285` 套零外部依赖交互式 H5 精读页（`docs/h5/` & `docs/h5-academy/`）、`1,337` 套交互式 Sizer 与 7-Card 评测报告，以及 `680` 套可一键复核的 Python 定量模型**。围绕 **Cloud & AI Solution Architect** 最核心的四大能力支柱，形成了一套可随时在客户白板前手算复核的黄金工程体系：

1. **支柱一：大模型推理性能优化、PD 分离、并行切分与三级 KV 生命周期（`#623, #624, #628, #631, #633, #636, #637, #642, #651, #656, #669`）**
   - **PD 分离与动态配比（`#623`）**：当长输入 RAG/Agent（`>=4K`）并发 `>=16 GPU` 且具备 RDMA 网络时，通过 `2.4s` 权重常驻动态角色热切（`3P:1D ↔ 1P:3D`）+ `85%` Decode KV 反压门禁，将 `P99 TPOT` 从同池混部的 `68.4 ms` 压至 **`12.8 ms`（快 `5.34×`）**，全天节省 `50.0%` GPU。
   - **三级 KV Cache 生命周期与防重算（`#628, #669`）**：利用 Little's Law 将多轮 Agent 会话拆分为“活跃计算并发 $B_{\text{compute}}$（驻留 HBM3e）”与“工具/用户等待挂起会话 $B_{\text{paused}}$（占 `94%`，异步卸载至宿主机 `$6/GB` `L2 Pinned DDR5 216 GB/s` + `L3 Mooncake/LMCache RDMA`）”，将 `800` 并发 `32K` 会话的 `P95 TTFT` 从全量重算的 `2,840 ms` 压至 **`180 ms`（快 `15.78×`）**，所需 `H200` 从 `32 张` 砍至 **`12 张`（省卡 `62.5%`）**。
2. **支柱二：智算高速互联网络（Scale-Up `NVLink/NVL72` vs. Scale-Out `IB/RoCEv2`）与大规模稀疏 MoE 均衡（`#625, #632, #649, #654, #657, #659, #670`）**
   - **Scale-Up 与 Scale-Out 边界（`#625, #632, #649`）**：强制将稠密模型 `TP` 锁在机内 `NVLink`（或 `GB200 NVL72` `1,800 GB/s` 铜背板）域内；跨机采用 `Rail-Optimized` + `GPUDirect RDMA PIX（ACS=Off）` + `Spectrum-X 自适应路由 / IB NDR`，将有效 `busbw` 从 `53.8%` 拉升至 **`95.5%`**。
   - **671B MoE 大跨度专家并行（`#624, #670`）**：针对每词 `116` 次 `All-to-All` 集合通信，采用 **`Attention DP × Wide-EP` + 异步直通 RDMA（`4.2 µs` 门铃）+ 两级转发 + `EPLB` 热门专家冗余复制（负载倾斜 `3.80× → 1.14×`）+ 双微批重叠**，将单词暴露通信砍掉 **`90.5%`（`14.20 → 1.35 ms/tok`）**，单卡达标吞吐暴增 **`4.09×`（`640 → 2,620 tok/s/GPU`）**。
3. **支柱三：三道水位线 GPU 容量估算（Sizer）、`TPM/TPS/PTU` 精确换算与业务 SLA 指标体系（`#626, #629, #643, #644, #646, #658, #661, #667, #671`）**
   - **三道水位线算卡法则（`#626, #629`）**：$N_{\text{GPU}} = \max(N_{\text{mem}}, N_{\text{bw}}, N_{\text{comp}})$，配合异构硬件对口编排（`L40S` 跑 `ViT/Reranker/FIM`、`H100` 跑 `Prefill`、`H200/B200/MI325X` 跑 `Decode/MoE`），节省 `55.9%` 硬件成本。
   - **云端预置吞吐 `PTU` 归一化黄金公式（`#671`）**：$\text{TPM}_{\text{norm}} = \text{TPM}_{\text{in\_miss}} + 0.25\cdot\text{TPM}_{\text{in\_hit}} + 4.0\cdot\text{TPM}_{\text{out}}$，彻底杜绝忽略 `4.0×` 输出权重导致的峰值 `HTTP 429` 限流。
4. **支柱四：企业 AI 平台端到端架构、云 vs. K8s 成本拐点与高密机房供电/液冷 SRE（`#627, #630, #634, #635, #638–#641, #645, #647, #648, #650, #655, #660, #665, #666, #668, #672`）**
   - **三阶 Token FinOps 拐点（`#627, #655, #671`）**：日均负载 `<25%` 用 `Cached PAYGO`；`25%–62%` 用 **`P65 保底 PTU + AI Gateway 波峰溢出 PAYGO`（省 `62.8%`）**；`>62%` 用 **`AKS/K8s 自建 + 云端溢出 + 夜间批处理/GRPO 潮汐共池`（省 `72.0%`，综合利用率 `88.5%`）**。
   - **高密智算机房供电与液冷改造（`#668`）**：用 **`ORv3 48V 超级电容 + 锂电 BESS 斜率限制`** 将 `15 ms` 全集群同步阶跃冲击从 `75.0%` 压至 **`11.5%`**（算力仅损 `0.8%`）；无冷冻水老旧机房用 **`L2A 液对风旁路 CDU`（`75 kW/柜`）** 6 周快改，新建超节点机房标配 **`L2L 温水直冷`（`140 kW/柜`，`PUE 1.11`）**。

```mermaid
flowchart TB
    subgraph P1["支柱一：推理引擎、PD分离、并行切分与三级KV卸载 (#623,#624,#656,#669)"]
        A1["动态 PD 分离 (3P:1D ↔ 1P:3D)\nP99 TPOT 68.4ms -> 12.8ms (-50% GPU)"]
        A2["三级 KV 卸载 (FP8 + L2 DDR5 + L3 RDMA)\n800路 32K 会话 TTFT 快 15.78x · 32->12 H200"]
    end
    subgraph P2["支柱二：Scale-Up/Out 智算网络与 Wide-EP MoE 均衡 (#625,#632,#649,#654,#670)"]
        B1["GPUDirect RDMA PIX + Spectrum-X/IB\n有效 busbw 95.5% · MoR DAC/LPO 省 62.7%"]
        B2["671B Wide-EP + 异步直通 + EPLB 热门专家复制\n116次 All-to-All 暴露延迟 -90.5% · 吞吐 4.09x"]
    end
    subgraph P3["支柱三：三道水位线算卡、Little's Law 与归一化 PTU (#626,#629,#667,#671)"]
        C1["N_GPU = max(显存水位, HBM带宽水位, Prefill算力水位)\n区分 GPU 活跃并发 vs. 工具等待挂起并发"]
        C2["归一化 PTU = In_Miss + 0.25·In_Hit + 4.0·Out_TPM\nP65 保底 PTU + 35% 波峰溢出省 62.8%"]
    end
    subgraph P4["支柱四：企业 AI 平台、AI 网关、机密计算与供电液冷 (#627,#641,#665,#666,#668)"]
        D1["APIM + Envoy GIE 前缀亲和 (78.4% 命中)\nPPCIE NVLink CC 将 TP=8 机密税压至 4.8%"]
        D2["48V 超级电容 + BESS 压平 75%->11.5% di/dt 阶跃\n无水机房 L2A 75kW/柜 · 新建 L2L 140kW PUE 1.11"]
    end
    P1 --> P3
    P2 --> P3
    P3 --> P4
```

---

## 二、50 轮（`#623–#672`）四大核心支柱速查与量化收益总表

| 架构师核心支柱 | 涵盖专题代表轮次 | 传统未优化基线痛点 | 50 轮架构师黄金方案量化指标 | 核心成本 / 性能改善幅度 |
| --- | --- | --- | --- | --- |
| **1. 推理 PD 分离、并行加速与三级 KV 生命周期** | `#623, #624, #628, #631, #633, #636, #637, #642, #651, #656, #669` | 同池混部 `TPOT 58.4ms`；多轮 `32K` Agent `74.2%` 算力浪费在重算（`TTFT 2,840ms`，`32× H200`） | 动态 PD + `FP8 KV8` + `L2 DDR5 (216GB/s)` + `L3 RDMA` + `SGLang/vLLM V1` | **`P95 TTFT 180ms`（快 `15.78×`）、`P99 TPOT 10.8–12.4ms`、省卡 `62.5%`** |
| **2. Scale-Up/Out 智算网络与稀疏 MoE `Wide-EP`** | `#625, #632, #649, #654, #657, #659, #670` | 哈希极化与 `3.80×` 热门专家倾斜致 `busbw` 跌至 `26.3%`，每词暴露通信 `14.20ms`（`640 tok/s/GPU`） | `PIX RDMA + Spectrum-X/IB + Wide-EP 异步直通 + EPLB (1.14×) + MoR DAC/LPO` | **暴露通信 `1.35ms`（`-90.5%`）、单卡吞吐 `2,620 tok/s`（`4.09×`）、线缆省 `62.7%`** |
| **3. 三道水位线 GPU Sizer 与 `TPM/TPS/PTU` 换算** | `#626, #629, #643, #644, #646, #658, #661, #667, #671` | 仅按显存买卡致 `Goodput` 跌至 `58.2%`；忽略 `4.0×` 输出权重或按 `100%` 峰值买 `PTU`（`68%` 闲置） | $\max(N_{\text{mem}}, N_{\text{bw}}, N_{\text{comp}})$ + 异构对口 + 归一化 `P65 PTU + 溢出` | **定容准确度 `99.4%`、双 SLA `Goodput 99.5%`、云端 `PTU` 账单省 `62.8%`** |
| **4. 平台 FinOps、机密计算与高密供电液冷 SRE** | `#627, #630, #634, #635, #638, #640, #641, #645, #650, #655, #660, #665, #666, #668, #672` | 商业 API `$0.480/1M`；机密计算 `TP=8` 慢 `28.5%`；同步 `AllReduce` `75%` 阶跃跳闸 | `AKS 潮汐共池 (88.5% 利用率)` + `PPCIE (4.8% 损耗)` + `48V CBU/BESS (11.5% 阶跃)` + `L2A/L2L` | **单百万达标词成本降至 `$0.044/1M`（降低 `10.91×`）、零跳闸、`PUE 1.11`** |

---

## 三、架构师客户现场 5 分钟全栈定容核对清单（Master Checklist）

- [ ] **第 1 步（拆解活跃计算并发与挂起等待并发）**：用 $B_{\text{compute}} = \text{QPS} \times T_{\text{gpu}}$ 定容 `HBM3e` 热工作集，用 $B_{\text{paused}} = \text{QPS} \times T_{\text{wait}}$ 定容宿主机 `2 TB Pinned DDR5 + L3 RDMA` 卸载池（`#669`）。
- [ ] **第 2 步（三道水位线取最大值并绑定并行拓扑）**：Dense `70B` 锁在机内 `NVLink TP=4/8`；稀疏 `671B MoE` 采用 `Attention DP × Wide-EP` + `EPLB` 热门专家复制 + 双微批重叠（`#626, #670`）。
- [ ] **第 3 步（云端 `PTU` 归一化折算 vs. `AKS/K8s` 成本拐点拍板）**：按 $W_{\text{out}}=4.0$ 与 `75%` 前缀缓存抵扣计算归一化 `TPM`；`25%–62%` 负载率配 `P65 PTU + APIM PAYGO 溢出`，`>62%` 稳态负载切 `AKS/K8s + 夜间批处理/GRPO 潮汐共池`（`#627, #671`）。
- [ ] **第 4 步（高密机房供电平滑与液冷交付门禁）**：机柜断路器按 `1.25× Excursion` 选型，配置 `ORv3 48V 超级电容 + 锂电 BESS` 将 `15 ms` 阶跃压至 `11.5%`；存量无水机房用 `L2A Sidecar CDU (75 kW/柜)`，新建高密机房用 `L2L (140 kW/柜, PUE 1.11)`（`#668`）。
