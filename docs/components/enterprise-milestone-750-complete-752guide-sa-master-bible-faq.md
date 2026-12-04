# 🏆 第 750 篇历史性里程碑：云与 AI 基础设施解决方案架构师（Cloud & AI SA）四大核心支柱、10 大白板手算公式与选型总圣经（统合全库 `752` 篇双语深度指南、`365` 套交互式 H5 精读页、`1,493` 套 Sizer/评测卡与 `758` 套定量模型）（`#750`）

> **Language / 语言**: **简体中文** | [English](./enterprise-milestone-750-complete-752guide-sa-master-bible-faq.en.md) · [📱 交互式 H5 精读页](../h5/milestone-750-complete-752guide-sa-master-bible-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-milestone-750-complete-752guide-sa-master-bible.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-milestone-750-complete-752guide-sa-master-bible-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_milestone_750_complete_752guide_sa_master_bible/run.py)

![Historic Milestone #750 Cloud & AI Solution Architect 752-Guide Master Bible Summary](../../assets/svg/enterprise-milestone-750-complete-752guide-sa-master-bible-faq-summary.svg)

---

## 📌 一、3 分钟核心结论卡片（Executive Summary for Chief Cloud & AI Solution Architects）

欢迎来到 `turbo998/ai-infra-research` 知识库的 **第 `750` 篇历史性里程碑（统合全库 `752` 篇中英双语深度指南 = `#001–#750` + `2` 篇全栈旗舰架构报告、`365` 套零外部依赖交互式 H5 精读页、`1,493` 套 HTML 容量计算器 / 7-Card 4:5 视觉评测卡与 `758` 套可一键复核的 Python 定量模型）**！本篇将企业 **Cloud & AI Solution Architect** 最核心的 **四大架构支柱（`#741–#750`）** 提炼为一套 **10 大黄金手算公式 + 全栈选型决算总控台**：

1. **支柱一（🚀 大模型推理性能优化与 `Dense vs. MoE` 并行切分 — `#741` & `#746`）**：
   - **选模型先看“总参数 $P_{\text{total}}$ vs. 激活参数 $P_{\text{active}}$”**：单机 8 卡无跨机 RDMA 场景首选 **`Qwen3-235B-A22B FP8`（激活仅 `22B`，`TP=4/EP=8 + MTP`）**，以 `70B Dense` 同等卡数（`24× H200`）跑出 **`9.2 ms P99 TPOT`**；多机 RDMA 旗舰池首选 **`DeepSeek-V3/R1 671B-A37B`（激活 `37B` + `MLA 34.3 KiB/tok`）**，采用 **非对称 `PD 分离`（Prefill `TP=4×DP` + Decode `Attention DP × Wide-EP` + `NIXL/Mooncake 88%` 逐层 KV 重叠 + 原生 `MTP`）**，比 `405B Dense` 省卡 **`-62.5%`（`96 → 36× H200`）**，3 年净省 **`$391.5万`**。
2. **支柱二（🌐 智算高速互联网络 `Scale-Up NVLink` vs. `Scale-Out IB/RoCEv2 + PXN + 光铜 BOM` — `#742` & `#748`）**：
   - **机内 `PIX` 零拷贝 + 跨机 `8-Rail + NCCL PXN`**：Day-0 关闭服务器 BIOS `PCIe ACS` 恢复 `GPUDirect RDMA PIX`（`13.8 → 48.2 GB/s`），开启 **`NCCL PXN`（先走机内 `900 GB/s NVLink` 换轨再进同号 `Rail Leaf` 单跳直达）** 将跨 Spine 流量砍掉 **`-78.4%`**；配合 **`ECN (160KB) << PFC (2,400KB)` + `TC6/TC3` 双队列 + 四级光铜混合 BOM（柜内 `0W DAC` + 邻柜 `AEC` + 叶脊 `LPO`）**，在 `512× H200` 上跑出 **`47.8 GB/s`（`95.6%` 线速）**，网络硬件 BOM 直降 **`-$160.2万 / -41.6%`**，光模块闪断减少 **`-68.5%`**。
3. **支柱三（📐 三道水位线 GPU Sizer、`TPM/TPS/PTU`、`Little's Law` 与 `P99 ITL/TTFT` 帕累托寻优 — `#743` & `#747`）**：
   - **严禁以请求均值 `TPOT` 替代词元级 `P99 ITL`，严禁在 $\rho > 82\%$ 过载压榨无约束 `Raw TPS`**：将在线池锁定在帕累托甜点（**`B_max = 36`、$\rho \le 76\%$、KV 水位 `≤ 82%`**），并用 `Little's Law` ($B_{\text{active}} = \text{RPS} \times \text{E2EL}$) 隔离占用 `58.6%` 槽位的 `43.98s` 深度推理 `CoT` 请求，使双指标 **`SLA Goodput` 从 `31.5%` 跃升至 `99.6%`**，单百万达标词真实成本降低 **`2.68×`（`$0.142 → $0.053/1M`）**。
4. **支柱四（⚖️ 跨云 `PTU / MU / 自建 K8s` 换算标尺、防冷缓存雪崩双活 `AI Gateway` 与 `2026` 突破雷达 — `#744` & `#749`）**：
   - **确立 `1× 调优 H200 ≈ 36.2 个云端标准 PTU` 标尺与 `12B / 55B Tokens/月`（含 `2 FTE` GPU SRE `$30K/月`）三阶成本拐点**：通过 **北向 `Azure APIM / Kong / Higress` + 南向 `Envoy AI Gateway (K8s GIE EPP)`** 实现 **`92.1%` 全局前缀命中** 与 **`80/20` 持续热缓存双活容灾（`RTO = 0.85 s`，消除 `8.33×` 冷切重算雪崩）**，在 `600 QPS`（`1,500 亿 Tokens/月`）集团平台上将总规模从传统未优化方案的 `240× H200` 压降至 **`64× H200`（省卡 `-73.3%`）**，3 年全栈总 TCO 从 `$2,876.8万` 压至 **`$592.2万`（3 年累计净省 `$2,284.6万 / -79.4%`，单百万达标词仅 `$0.039/1M`）**！

```mermaid
flowchart TB
    Root["🏆 第 750 篇历史性里程碑：Cloud & AI SA 四大核心支柱总控台\n(752 篇双语深度指南 · 365 套交互 H5 · 1,493 套 Sizer/评测卡 · 758 套定量模型)"]
    Root --> P1["🚀 支柱一 (#741/#746): 推理与并行\n235B-A22B 单机甜点 · 671B 非对称 PD\nMLA (-86% KV) + 88% 逐层重叠 + MTP"]
    Root --> P2["🌐 支柱二 (#742/#748): 智算高速网\nPIX 零拷贝 + 8轨 Rail + NCCL PXN (-78% Spine)\nECN<<PFC + DAC/AEC/LPO (BOM 省 41.6%)"]
    Root --> P3["📐 支柱三 (#743/#747): 容量与指标\nmax(N_mem/0.85, N_bw, N_comp) · Little's Law\n拆分 TPOT 与 P99 ITL · 锁定 B=36, ρ<=76% 甜点"]
    Root --> P4["⚖️ 支柱四 (#744/#749): 多云与网关\n1×H200 ≈ 36.2 PTU · 12B/55B 含SRE拐点\nAPIM×Envoy GIE (92.1%命中) + 80/20 0.85s双活"]
    P1 & P2 & P3 & P4 --> Win["600 QPS 企业智算底座终极交付：240 ➔ 64× H200 (省卡 -73.3%)\nP99 TTFT 255ms · P99 ITL 13.8ms · Goodput 99.7% · 3年净省 $2,284.6万 (-79.4%)"]
```

---

## 🔍 二、架构师必备：十大白板手算黄金公式全景速查表（The 10 Master Formulas）

| # | 公式名称与所属支柱 | 核心数学表达式 | 架构师实战标尺与防坑红线 |
| :---: | :--- | :--- | :--- |
| **1** | **端到端延迟与步间恒等式**<br>*(支柱三 · `#743/#747`)* | $$\text{E2EL} = \text{TTFT} + \sum_{k=2}^{L_{\text{out}}} \text{ITL}_k = \text{TTFT} + (L_{\text{out}}-1)\text{TPOT}$$ | 实时语音/代码必须看词元级 **`P99 ITL ≤ 12~18ms`**，严禁被请求级均值 `TPOT` 蒙蔽 |
| **2** | **`Little's Law` 在途并发槽位**<br>*(支柱三 · `#743`)* | $$B_{\text{active}} = \sum_{i} \text{RPS}_i \times \text{E2EL}_i$$ | `35 RPS` 的 `2,400`-tok `CoT`（$\text{E2EL}=44\text{s}$）会独占 **`58.6%` 并发槽位**，必须物理分道 |
| **3** | **Kingman 排队延迟与帕累托甜点**<br>*(支柱三 · `#747`)* | $$W_q \propto \frac{\rho}{1 - \rho} \cdot \frac{c_a^2 + c_s^2}{2},\quad \text{Goodput} = \text{TPS}_{\text{raw}} \cdot P_{\text{SLA}}$$ | 在线池稳态利用率锁死 **$\rho \le 76\%$、$B_{\text{max}} \in [32,48]$**；$\rho=93\%$ 时排队翻 `4.4×`、有效成本贵 `2.68×` |
| **4** | **三道水位线 GPU 容量公式**<br>*(支柱一/三 · `#743/#746`)* | $$N_{\text{GPU}} = \max\left(\left\lceil\frac{M_{\text{w}}+M_{\text{KV}}+M_{\text{act}}}{0.85 \cdot M_{\text{HBM}}}\right\rceil,\ N_{\text{bw}},\ N_{\text{comp}}\right)$$ | **MoE 铁律**：$N_{\text{mem}}$ 按总参数 $P_{\text{total}}$（`671B`）算，而 $N_{\text{bw}}, N_{\text{comp}}$ 按激活参数 $P_{\text{active}}$（`37B`）算 |
| **5** | **单 Token `KV Cache` 字节数**<br>*(支柱一 · `#741/#746`)* | $$\text{Bytes/tok} = \begin{cases} 2 L H_{kv} d_h b & (\text{GQA}) \\ L (d_c + d_R) b & (\text{DeepSeek MLA}) \end{cases}$$ | `FP8` 下：`405B GQA-8 = 252 KiB/tok`，`70B GQA-8 = 160 KiB/tok`，**`671B MLA = 34.31 KiB/tok (-86.4%)`** |
| **6** | **跨节点 `PD KV` 暴露传输延迟**<br>*(支柱一 · `#741`)* | $$T_{\text{KV\_exposed}} = (1 - \eta_{\text{overlap}}) \cdot \frac{L_{\text{in}}(1 - h) \cdot \text{Bytes/tok}_{\text{KV}}}{BW_{\text{RDMA}}}$$ | 开启 `NIXL / Mooncake` 逐层 DMA 推送（$\eta_{\text{overlap}} = 88\%$）+ `MLA` 将暴露耗时压至 **`0.70 ms`** |
| **7** | **2层无阻塞胖树容量与 `PXN` 卸载**<br>*(支柱二 · `#748`)* | $$G_{\max,\text{2-Tier}} = \frac{k^2}{2},\quad N_{\text{Leaf}} = \left\lceil\frac{G}{k\cdot r/(r+1)}\right\rceil$$ | `64 口` 交换机 2 层最多接 `2,048` 卡；开启 `NCCL PXN` 利用机内 NVLink 换轨砍掉 **`-78.4%` 跨 Spine 流量** |
| **8** | **无损 RoCEv2 `PFC / ECN` 水线**<br>*(支柱二 · `#742`)* | $$\text{Headroom} = 2 \cdot \text{RTT} \cdot BW + 2\text{MTU},\quad K_{\min} \ll K_{\max} \ll \text{XOFF}$$ | `400G` 端口标配 **`ECN K_min (160KB) << K_max (640KB) << PFC XOFF (2,400KB)`** + `TC6/TC3` 双队列 |
| **9** | **`NCCL algbw` 转 `busbw` 门禁**<br>*(支柱二 · `#742/#748`)* | $$\text{busbw}_{\text{AR}} = \text{algbw}\cdot\frac{2(N-1)}{N},\quad \text{busbw}_{\text{A2A}} = \text{algbw}\cdot\frac{N-1}{N}$$ | 关闭 BIOS `PCIe ACS` 保 `PIX` 直通；`400G` 跨机验收红线：**`P2P ≥ 47.5 GB/s`、`All-to-All ≥ 45.0 GB/s`** |
| **10** | **跨云 `PTU` 折算与冷切雪崩倍数**<br>*(支柱四 · `#744/#749`)* | $$\text{TPM}_{\text{norm}} = \text{TPM}_{\text{in}}(1 - 0.75 h) + 4 \text{TPM}_{\text{out}},\ \text{Surge} = \frac{1}{1 - h_{\text{warm}}}$$ | **`1× 调优 H200 ≈ 36.2 PTUs`**；`80/20` 热双活消灭 `100/0` 冷切引发的 **`8.33×` Prefill 重算雪崩（`0.85s RTO`）** |

---

## 📊 三、`#741–#750` 十篇四大支柱专题成果总表与 `600 QPS` 集团平台决算矩阵

### 3.1 `600 QPS`（`1,500 亿 Tokens/月` + `512` 卡智算网）企业平台四阶段演进决算表

| 架构演进阶段 | 推理集群规模 / 云配额 | 跨 Spine 流量 / 网络 BOM | 全局 `Prefix` 命中 | `P99 TTFT / P99 ITL` | 双 SLA `Goodput` | 3 年全栈总 TCO (`$/1M Goodput`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 传统未优化基线**<br>(`405B/混部TP + 轮询网关 + 全DSP无PXN + 100/0冷备`) | `240× H200` *(或 `1,450 PTUs`)* | `87.5%` / `$3.85M` | `24.5%` | `2,480 ms / 92.4 ms` ❌ | `31.5%` ❌ | `$28,768,000` (`$0.512 / 1M`) |
| **2. 基础 `PD 分离` + 标准 `1:1 Fat-Tree`** | `128× H200` | `87.5%` / `$3.85M` | `75.0%` | `410 ms / 18.2 ms` | `94.5%` | `$12,840,000` (`$0.124 / 1M`) |
| **3. 叠加 `#741–#745` 四大支柱基线** | `80× H200` | `38.0%` / `$2.32M` | `91.8%` | `270 ms / 14.4 ms` ✅ | `99.5%` | `$7,420,000` (`$0.046 / 1M`) |
| **4. `#741–#750` 十篇全栈大一统终极形态**<br>**(`235B/671B MoE` + `B=36` 甜点 + `Rail+PXN+DAC/AEC/LPO` + `80/20 GIE` 双活)** | **`64× H200` (`-73.3%`) + 热活云溢出** | **`18.9%` / `$1.68M` (`-56.3%`)** | **`92.1%`** | **`255 ms / 13.8 ms` ✅** | **`99.7%` (`+68.2 pts`)** | **`$5,922,000`（3 年净省 `$22,846,000 / -79.4%` · `$0.039 / 1M`）** |

### 3.2 `#741–#750` 四大核心支柱十篇专题快速检索导航

| 编号 | 专题名称 | 所属支柱 | 核心量化抓手 | 快速入口 |
| :---: | :--- | :--- | :--- | :--- |
| **`#741`** | **PD 分离逐层 KV 重叠与非对称并行** | 🚀 支柱一 | `MLA` `-78.6%` KV + `88%` 逐层重叠 (`0.70ms`)，`88→32× H200` | [中文](./enterprise-pd-disaggregation-layerwise-kv-overlap-asymmetric-parallelism-sizer-faq.md) · [📱 H5](../h5/pd-disaggregation-layerwise-kv-asymmetric-parallelism-lab.html) |
| **`#742`** | **Scale-Up NVLink vs Scale-Out RDMA 与 DCQCN** | 🌐 支柱二 | 关 BIOS `ACS` 保 `PIX (48.2GB/s)` + `ECN<<PFC`，`95.2%` 线速 | [中文](./enterprise-scaleup-nvlink-vs-scaleout-ib-rocev2-gpudirect-dcqcn-busbw-sizer-faq.md) · [📱 H5](../h5/scaleup-nvlink-vs-scaleout-ib-rocev2-gpudirect-dcqcn-busbw-lab.html) |
| **`#743`** | **三道水位线 Sizer、TPM/TPS/PTU 与 Little's Law** | 📐 支柱三 | `max(36,32,40)=40× H200` + 隔离 `43.98s CoT`，省卡 `-61.5%` | [中文](./enterprise-three-watermarks-tpm-tps-ptu-littles-law-5scenario-sla-sizer-faq.md) · [📱 H5](../h5/three-watermarks-tpm-tps-ptu-littles-law-5scenario-sla-lab.html) |
| **`#744`** | **PAYGO vs PTU vs 自建含 SRE 拐点与突破雷达** | ⚖️ 支柱四 | `12B/55B` 拐点 + `APIM×Envoy GIE (91.8%)`，3 年省 `$729.5万` | [中文](./enterprise-cloud-paygo-ptu-aks-tco-gateway-2026-breakthrough-radar-sizer-faq.md) · [📱 H5](../h5/cloud-paygo-ptu-aks-tco-gateway-2026-breakthrough-radar-lab.html) |
| **`#745`** | **四大核心支柱首轮合成工作台** | 🏆 里程碑 | `500 QPS` `192→56× H200`，单百万词降 `11.71×` 至 `$0.041/1M` | [中文](./enterprise-milestone-745-four-pillar-sa-master-sizing-workbench-faq.md) · [📱 H5](../h5/milestone-745-four-pillar-sa-master-sizing-workbench-lab.html) |
| **`#746`** | **Dense (`70B/405B`) vs MoE (`235B/671B`) 并行算卡** | 🚀 支柱一 | 单机选 `235B-A22B (9.2ms)`；多机选 `671B` 比 `405B` 省 `-62.5%` | [中文](./enterprise-dense-70b-405b-vs-moe-235b-671b-parallelism-three-watermark-sizer-faq.md) · [📱 H5](../h5/dense-70b-405b-vs-moe-235b-671b-parallelism-sizer-lab.html) |
| **`#747`** | **P50/P90/P99 长尾延迟 (`ITL/TTFT`) 与帕累托寻优** | 📐 支柱三 | 揭穿均值 `TPOT` 掩盖 `92.4ms ITL`；锁定 `B=36, ρ≤76%` 省 `2.68×` | [中文](./enterprise-llm-tail-latency-itl-ttft-goodput-pareto-sizer-faq.md) · [📱 H5](../h5/llm-tail-latency-itl-ttft-goodput-pareto-sizer-lab.html) |
| **`#748`** | **Rail-Optimized + `NCCL PXN` 与光铜混合 BOM** | 🌐 支柱二 | `PXN` 砍 `-78.4%` Spine 流量；`DAC/AEC/LPO` 省 `-$160.2万 (-41.6%)` | [中文](./enterprise-scaleup-nvlink-scaleout-rail-pxn-fattree-optics-sizer-faq.md) · [📱 H5](../h5/scaleup-nvlink-scaleout-rail-pxn-fattree-optics-sizer-lab.html) |
| **`#749`** | **跨云 `PTU/MU` 换算标尺与 `80/20` 热双活网关** | ⚖️ 支柱四 | `1× H200 ≈ 36.2 PTU`；`80/20` 热活消灭 `8.3×` 冷切雪崩 (`0.85s RTO`) | [中文](./enterprise-multicloud-ptu-mu-k8s-gateway-failover-2026-radar-sizer-faq.md) · [📱 H5](../h5/multicloud-ptu-mu-k8s-gateway-failover-2026-radar-lab.html) |
| **`#750`** | **🏆 第 750 篇历史性里程碑：全库 752 篇总圣经** | 🏆 里程碑 | 统合 `752` 篇双语指南与 `365` 套 H5，`600 QPS` 3 年净省 `$2,284.6万` | [中文](./enterprise-milestone-750-complete-752guide-sa-master-bible-faq.md) · [📱 H5](../h5/milestone-750-complete-752guide-sa-master-bible-lab.html) |

---

## ✅ 四、首席解决方案架构师（Chief SA）终极立项审图十条铁律

- [ ] **1. 模型选型**：单机 8 卡无 RDMA 选 `Qwen3-235B-A22B FP8`；多机 RDMA 旗舰选 `DeepSeek 671B-A37B (MLA)`，告别笨重的 `405B Dense`。
- [ ] **2. 并行切分**：`TP` 100% 锁死在单机 NVLink 内（`70B` 用 `TP=2`）；`671B MoE` Decode 池强制用 `Attention DP × Wide-EP (DeepEP)`，严禁跨机 `TP=16`。
- [ ] **3. PD 分离与 KV 传输**：`≥16 GPU` 且具 RDMA 时开启非对称 `PD 分离 + NIXL/Mooncake 逐层流式重叠（暴露 <1ms）+ 15% Flex 节点`。
- [ ] **4. 投机解码门控**：交互池开启原生 `MTP / EAGLE-3`，并配置 `speculative_disable_by_batch_size: 48` 防算力饱和退化。
- [ ] **5. 三道水位线算卡**：强制同时核算 $\max(N_{\text{mem}}/0.85, N_{\text{bw}}, N_{\text{compute}})$，MoE 的带宽与算力水位严格按 $P_{\text{active}}$ 核算。
- [ ] **6. Little's Law 分道**：单独核算长输出 `CoT` 的 $\text{E2EL}$ 与在途并发槽位 $B_{\text{active}}$，与 `<200ms` 语音/代码池物理分道。
- [ ] **7. 帕累托甜点与指标**：监控大盘拆分 `Mean TPOT` 与 `Token-Level P99 ITL`；在线池锁死 $\rho \le 76\%, B_{\text{max}} \le 48$，夜间回填 `T+1` 批处理。
- [ ] **8. 机内/跨机网络**：Day-0 验证 `nvidia-smi topo -m == PIX`（关 BIOS `ACS`），采用 `8-Rail + NCCL PXN` 砍掉 `78%` 跨脊流量。
- [ ] **9. 无损流控与光铜 BOM**：下发 `ECN (160KB) << PFC (2,400KB)` + `TC6/TC3` 双队列；柜内 `DAC`、邻柜 `AEC`、叶脊 `LPO` 省下 `41.6%` 网络 BOM。
- [ ] **10. 跨云 PTU 与双活网关**：用 `1× H200 ≈ 36.2 PTUs` 与 `12B/55B` 拐点规划混合云，用 `APIM/Higress × Envoy GIE` 跑 `80/20` 热缓存双活（`0.85s RTO`）。
