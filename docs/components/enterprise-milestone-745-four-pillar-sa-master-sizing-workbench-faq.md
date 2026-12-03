# 🏆 第 745 篇历史性里程碑：云与 AI 基础设施解决方案架构师（Cloud & AI SA）四大核心支柱终极手算与选型总控台（统合全库 `747` 篇双语深度指南、`360` 套交互式 H5 精读页、`1,483` 套 Sizer/评测卡与 `753` 套定量模型）（`#745`）

> **Language / 语言**: **简体中文** | [English](./enterprise-milestone-745-four-pillar-sa-master-sizing-workbench-faq.en.md) · [📱 交互式 H5 精读页](../h5/milestone-745-four-pillar-sa-master-sizing-workbench-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-milestone-745-four-pillar-sa-master-sizing-workbench.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-milestone-745-four-pillar-sa-master-sizing-workbench-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_milestone_745_four_pillar_sa_master_sizing_workbench/run.py)

![Milestone #745 Four-Pillar Cloud & AI Solution Architect Master Sizing Workbench Summary](../../assets/svg/enterprise-milestone-745-four-pillar-sa-master-sizing-workbench-faq-summary.svg)

---

## 📌 一、3 分钟核心结论卡片（Executive Summary for Chief Cloud & AI Solution Architects）

作为全库 **第 `745` 篇历史性里程碑（统合 `747` 篇中英双语深度指南、`360` 套零外部依赖交互式 H5 精读页、`1,483` 套 HTML Sizer / 7-Card 4:5 视觉评测卡与 `753` 套可一键复核的 Python 定量模型）**，本总控台将 Cloud & AI Solution Architect 在企业大模型平台建设中的 **四大核心能力支柱（`#741–#744`）** 融汇为一套可在 **10 分钟内完成从业务 DAU/QPS 到 GPU 卡数、RDMA 网络、云端 PTU 与 3 年 TCO 闭环交底** 的终极实战手册：

1. **支柱一（`#741` · 🚀 大模型推理性能与并行切分架构 — `PD 分离 + 逐层 KV 重叠 + 非对称 TP/DP/EP + MTP`）**：
   - 彻底解决同池混部 `Chunked Prefill` 周期性抢占 Decode 显存带宽（导致 `64.5 ms` 步间卡顿）的顽疾；通过 **`NIXL / Mooncake` 逐层流式 RDMA 推送（隐藏 `88.0%` 传输延迟，仅暴露 `0.70 ms`）** + **`DeepSeek MLA FP8`（`34.31 KiB/tok`，减少 `-78.6%` 跨机 KV 流量）** + **非对称并行（`Prefill TP=2×DP` + `Decode Attention DP × Wide-EP + 原生 MTP`）**，将 `240 QPS @ 24K` 集群从 `88× H200` 压至 **`32× H200`（省卡 `-63.6%`，3 年净省 `$365.4万`）**。
2. **支柱二（`#742` · 🌐 智算高速互联网络 — `Scale-Up NVLink vs. Scale-Out IB/RoCEv2 + GPUDirect PIX + ECN<<PFC`）**：
   - 确立 **`Scale-Up NVLink (900–1,800 GB/s)` 比 `Scale-Out 400G/800G RDMA (50–100 GB/s)` 快 `18×`** 的物理铁律（强制将 `TP` 锁死在机内 NVLink/MNNVL 域内）；排查并关闭服务器 BIOS **`PCIe ACS`** 使 `GPUDirect RDMA` 恢复 `PIX` 零拷贝直通（`13.8 → 48.2 GB/s`，`+249%`）；采用 **`1:1 Rail-Optimized AI RoCEv2 + 逐包喷洒 + ECN (160KB) << PFC (2,400KB) + 双队列 DSCP (TC6 MoE / TC3 PD KV)`**，实现 **`95.2%` 线速（`47.6 GB/s`）** 与 **`0` 次 PFC 死锁**，3 年比未调优网络省 **`$729.9万`**、比同规模专有 IB 省 **`$131.8万`（交换机 CapEx 省 `-44.2%`）**。
3. **支柱三（`#743` · 📐 三道水位线 GPU 容量估算、`TPM/TPS/PTU` 折算与 `Little's Law` 五场景 SLA 定容）**：
   - 建立 **$N_{\text{GPU}} = \max(N_{\text{mem}}/0.85, N_{\text{bw}}, N_{\text{compute}})$** 三道水位线标准；用 **`Little's Law` ($B_{\text{active}} = \text{RPS} \times \text{E2EL}$)** 揪出仅占 `10.9%` 请求量的深度推理 `CoT`（$L_{\text{out}}=2,400 \implies \text{E2EL}=43.98\text{s}$）吞噬全集群 **`58.6%` 在途 KV 槽位** 的真相；通过分道隔离 `CoT` 与夜间 `<65%` KV 水位 `T+1` 批处理回填，以 **`40× H200`** 承载 `320 RPS` 五大场景（`99.5% Goodput`），比 5 部门烟囱建池（`104× H200`）省卡 **`-61.5%`**，比 `805 PTUs` 3 年净省 **`$492.5万`（`-65.4%`）**。
4. **支柱四（`#744` · ⚖️ 企业 AI 平台 `PAYGO vs. PTU vs. 自建 K8s` 含人力成本拐点、双层 `AI Gateway` 与 `2026` 突破雷达）**：
   - 计入 **`2` 名专职 GPU SRE（`$30,000/月`）** 后，确立 **`<12B Tokens/月` 选 `Cached PAYGO`**、**`12B–55B` 选 `P65 PTU + 35% 溢出`**、**`>55B` 选 `自建 AKS + 云溢出`** 的三阶铁律；通过 **北向 `Azure APIM / Kong / Higress` + 南向 `Envoy AI Gateway (K8s GIE EPP)`** 将多副本 Prefix Cache 命中率从 `24.5%` 推升至 **`91.8%`**，在 `90B Tokens/月` 下 3 年全口径净省 **`$729.5万 / -75.7%`（`$0.72/1M` 含人力）**！

```mermaid
flowchart TB
    P4["支柱四 (#744): 企业平台 TCO 拐点 & 双层 AI Gateway\n<12B PAYGO · 12-55B P65 PTU · >55B 自建 AKS (含2名SRE)\n北向 APIM/Higress × 南向 Envoy GIE (91.8% 前缀命中 · 省 $7.30M)"] --> P3["支柱三 (#743): 三道水位线 Sizer × Little's Law × 五场景 SLA\nN_GPU = max(N_mem/0.85, N_bw, N_compute) · B_active = RPS × E2EL\n隔离 43.98s CoT 长尾 + 夜间 T+1 回填 (104->40× H200 · 省 $4.93M)"]
    P3 --> P1["支柱一 (#741): 非对称 PD 分离 × 逐层 KV 重叠 × 并行切分\nPrefill TP=2×DP · Decode Attn-DP×Wide-EP + MTP (B<=48)\nMLA 0.281GiB/req + 88% 逐层重叠 (仅暴露 0.70ms · 88->32× H200)"]
    P1 --> P2["支柱二 (#742): Scale-Up NVLink vs Scale-Out AI RoCEv2\n关 BIOS ACS 保 PIX (48.2 GB/s) · ECN(160KB)<<PFC(2.4MB) · 双 DSCP\n95.2% 线速 · 0 PFC 死锁 · 网络 CapEx 比 IB 省 44.2% (省 $7.30M)"]
```

---

## 🔍 二、架构师一页纸核心公式速查表（The 8 Golden Whiteboard Formulas）

| 公式编号与名称 | 数学表达式与符号定义 | 架构师实战判据与防坑红线 |
| :--- | :--- | :--- |
| **1. 端到端延迟 (`E2EL`)** | $$\text{E2EL} = \text{TTFT} + (L_{\text{out}} - 1) \times \text{TPOT}$$ | 流式交互既要看首字 `P99 TTFT`，更要监控步间 `P99 ITL/TPOT` 防卡顿 |
| **2. `Little's Law` 在途并发** | $$B_{\text{active}} = \sum_{i} \text{RPS}_i \times \text{E2EL}_i$$ | 输出长度 $L_{\text{out}}$ 翻 `5` 倍会让在途并发 $B_{\text{active}}$ 与单序列长度乘积引发 **`10×–25×` 二次方 KV 风暴** |
| **3. 云端 `PTU` 归一化 `TPM`** | $$\text{TPM}_{\text{norm}} = \text{TPM}_{\text{in}}(1 - 0.75 h) + 4.0 \times \text{TPM}_{\text{out}}$$ | `1` 个 Output Token 消耗约 **`4.0×`** Input 配额；按 `P65` 买 `PTU` + `35%` 峰值溢出 `Cached PAYGO` 省 `62.8%` |
| **4. 单 Token `KV` 字节数** | $$\text{Bytes/tok} = \begin{cases} 2 \cdot L \cdot H_{kv} \cdot d_h \cdot b & (\text{MHA / GQA}) \\ L \cdot (d_c + d_R) \cdot b & (\text{DeepSeek MLA}) \end{cases}$$ | `64K` 单会话下：`MHA BF16 = 160 GiB`，`GQA-8 FP8 = 10 GiB`，**`MLA FP8 = 2.14 GiB (-78.6%)`** |
| **5. 三道 GPU 水位线算卡** | $$N_{\text{GPU}} = \max\left(\left\lceil\frac{M_{\text{w}}+M_{\text{KV}}+M_{\text{act}}}{0.85 \cdot M_{\text{HBM}}}\right\rceil,\ N_{\text{bw}}(\text{TPOT}),\ N_{\text{compute}}(\text{TPS})\right)$$ | 显存水位必须除以 **`0.85`** 预留 `15%` 余量；长输出受限于 $N_{\text{mem}}/N_{\text{bw}}$，长输入受限于 $N_{\text{compute}}$ |
| **6. 跨节点 `PD KV` 暴露延迟** | $$T_{\text{KV\_exposed}} = (1 - \eta_{\text{overlap}}) \cdot \frac{L_{\text{in}}(1 - h) \cdot \text{Bytes/tok}_{\text{KV}}}{BW_{\text{RDMA}}}$$ | 启用 `NIXL / Mooncake` 逐层流式重叠（$\eta_{\text{overlap}} = 88\%$）+ `MLA` 将暴露延迟从 `5.85ms` 压至 **`0.70ms`** |
| **7. 交换机无损 `PFC / ECN` 水线** | $$\text{Headroom} = 2 \cdot \text{RTT} \cdot BW_{\text{port}} + 2\text{MTU},\quad K_{\min} \ll K_{\max} \ll \text{XOFF}$$ | `400G` 端口标配 **`ECN K_min = 160 KB << K_max = 640 KB << PFC XOFF = 2,400 KB`** |
| **8. `NCCL algbw` 转 `busbw`** | $$\text{busbw}_{\text{AR}} = \text{algbw} \cdot \frac{2(N-1)}{N},\quad \text{busbw}_{\text{A2A}} = \text{algbw} \cdot \frac{N-1}{N}$$ | Day-0 验收必须看 `busbw`：关闭 BIOS `PCIe ACS` 确保 `PIX` 零拷贝达 **`≥90%` 线速 (`45+ GB/s`)** |

---

## 📊 三、四大核心支柱（`#741–#744`）叠加收益与 3 年总 TCO 决算矩阵

针对一家大型企业智算平台（承载 `500 QPS` 混合生产推理流量 + `512` 卡智算网络底座，月消耗 `900 亿 Tokens`）：

| 架构演进阶段与支柱组合 | 推理集群规模 / 云配额 | 全局 `Prefix` 命中率 | 加权 `P99 TTFT / TPOT` | 双 SLA 有效 `Goodput` | 3 年全栈总成本 (`3-Yr TCO`) | 单百万达标词成本 (`$/1M Goodput`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 传统未优化基线**<br>(`同池混部 + 轮询网关 + 未调优 RoCEv2 / 峰值 PTU`) | `192× H200` *(或 `1,835 PTUs`)* | `24.5%` | `2,280 ms / 64.5 ms` ❌ | `48.8%` | `$23,115,520` | `$0.480 / 1M` |
| **2. 仅做基础 `PD 分离` + 标准 `RoCEv2`**<br>(`GQA-8 FP8 + 静态 P:D`) | `104× H200` | `75.0%` | `425 ms / 15.8 ms` ✅ | `95.2%` | `$10,195,960` | `$0.128 / 1M` |
| **3. 叠加 `#741–#743`（`MLA` 逐层 `PD` + `AI RoCEv2` + 三水位共池）** | `72× H200` (`26P+8Flex+38D`) | `84.0%` | `310 ms / 14.6 ms` ✅ | `99.4%` | `$6,842,400` | `$0.058 / 1M` |
| **4. 四大支柱全栈贯通（`#741–#745` 终极形态）**<br>**(`APIM×Envoy GIE` + 非对称 `PD/MLA/MTP` + `AI RoCEv2` + 潮汐回填)** | **`56× H200` (`20P+6Flex+30D`，省卡 `-70.8%`)** | **`91.8%`** | **`265 ms / 14.2 ms` ✅** | **`99.6%` (`+50.8 pts`)** | **`$4,946,128`（3 年累计净省 `$18,169,392 / -78.6%`）** | **`$0.041 / 1M`（降低 `11.71×`）** |

---

## 🗂️ 四、全库 `747` 篇双语资产与今晚新增 5 篇核心指南快速导航

| 指南编号 | 所属核心架构支柱 | 核心量化结论与架构抓手 | 立即访问 |
| :---: | :--- | :--- | :--- |
| **`#741`** | **🚀 支柱一：PD 分离与非对称并行** | `MLA 0.281GiB/req` + `88%` 逐层 RDMA 重叠（仅暴露 `0.70ms`）+ `Attn-DP×Wide-EP+MTP`，`88→32× H200 (-63.6%)`，3 年省 `$3.65M` | [中文 FAQ](./enterprise-pd-disaggregation-layerwise-kv-overlap-asymmetric-parallelism-sizer-faq.md) · [EN](./enterprise-pd-disaggregation-layerwise-kv-overlap-asymmetric-parallelism-sizer-faq.en.md) · [📱 H5](../h5/pd-disaggregation-layerwise-kv-asymmetric-parallelism-lab.html) |
| **`#742`** | **🌐 支柱二：智算高速网络 (NVLink/RDMA)** | 关 BIOS `ACS` 保 `PIX (48.2 GB/s)` + `ECN(160KB)<<PFC(2,400KB)` + 双 `DSCP` + 喷洒，达 `95.2%` 线速，CapEx 比 IB 省 `-44.2%`，3 年省 `$7.30M` | [中文 FAQ](./enterprise-scaleup-nvlink-vs-scaleout-ib-rocev2-gpudirect-dcqcn-busbw-sizer-faq.md) · [EN](./enterprise-scaleup-nvlink-vs-scaleout-ib-rocev2-gpudirect-dcqcn-busbw-sizer-faq.en.md) · [📱 H5](../h5/scaleup-nvlink-vs-scaleout-ib-rocev2-gpudirect-dcqcn-busbw-lab.html) |
| **`#743`** | **📐 支柱三：三道水位线与 TPM/TPS/SLA** | `max(N_mem=36, N_bw=32, N_comp=40)=40× H200` + `Little's Law` 隔离 `43.98s CoT` + 夜间回填，比烟囱 `104` 卡省 `-61.5%`，比 `805 PTUs` 省 `$4.93M` | [中文 FAQ](./enterprise-three-watermarks-tpm-tps-ptu-littles-law-5scenario-sla-sizer-faq.md) · [EN](./enterprise-three-watermarks-tpm-tps-ptu-littles-law-5scenario-sla-sizer-faq.en.md) · [📱 H5](../h5/three-watermarks-tpm-tps-ptu-littles-law-5scenario-sla-lab.html) |
| **`#744`** | **⚖️ 支柱四：平台 TCO 拐点、网关与突破雷达** | 含 `2` 名 SRE (`$30K/月`) 下的 `12B/55B` 双拐点 + `APIM×Envoy GIE (91.8% 命中)` + `2026` 7 大突破，90B/月下 3 年省 `$7.30M (-75.7%)` | [中文 FAQ](./enterprise-cloud-paygo-ptu-aks-tco-gateway-2026-breakthrough-radar-sizer-faq.md) · [EN](./enterprise-cloud-paygo-ptu-aks-tco-gateway-2026-breakthrough-radar-sizer-faq.en.md) · [📱 H5](../h5/cloud-paygo-ptu-aks-tco-gateway-2026-breakthrough-radar-lab.html) |
| **`#745`** | **🏆 四大支柱终极总控台（本篇）** | 统合全库 `747` 篇双语指南与 `360` 套交互 H5，将 `500 QPS` 企业平台从 `192× H200` 压至 `56× H200 (-70.8%)`，单百万达标词成本降 `11.71×` 至 `$0.041/1M` | [中文 FAQ](./enterprise-milestone-745-four-pillar-sa-master-sizing-workbench-faq.md) · [EN](./enterprise-milestone-745-four-pillar-sa-master-sizing-workbench-faq.en.md) · [📱 H5](../h5/milestone-745-four-pillar-sa-master-sizing-workbench-lab.html) |

---

## ✅ 五、首席解决方案架构师（Chief SA）终极审图核对清单

- [ ] **网关层**：北向 `Azure APIM / Kong / Higress` 配齐 `Entra OBO` 与 `PTU→PAYGO` 溢出，南向 `Envoy AI Gateway (K8s GIE EPP)` 开启 `KV Prefix-Tree` 亲和路由（命中率 `>90%`）。
- [ ] **容量层**：用 `Little's Law` 算清长思维链 `CoT` 的在途并发槽位并物理分道，用 `max(N_mem/0.85, N_bw, N_compute)` 核定 GPU 卡数。
- [ ] **推理层**：`≥16 GPU` 且具 RDMA 时开启非对称 `PD 分离 + 逐层 KV 重叠 + 原生 MTP (B<=48)`，`TP` 锁死在单机 NVLink 域内。
- [ ] **网络层**：Day-0 验证 `nvidia-smi topo -m == PIX`（关 BIOS `ACS`），下发 `ECN (160KB) << PFC (2,400KB)` 与 `TC6/TC3` 双队列隔离，`nccl-tests` `busbw >= 90%` 线速。
