# 🏆 第 `945` 篇指南 & 第 `560` 套交互式 H5 里程碑：云与 AI 解决方案架构师（Cloud & AI SA）今晚 35 轮（`#911–#945`）四大核心支柱速查圣经与 10 分钟汇报前自测精算台

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-milestone-945-thirtyfive-round-sa-cheatsheet-faq.en.md`)](enterprise-milestone-945-thirtyfive-round-sa-cheatsheet-faq.en.md)**
> 📱 **交互式 H5 自测总控台 (`🏆 #560 里程碑`)**: **[打开第 560 套 H5：四大核心支柱一页纸速查表、客户汇报前 8 题交互自测与 35 轮全栈算卡台](../h5/milestone-945-thirtyfive-round-sa-cheatsheet-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-milestone-945-thirtyfive-round-sa-cheatsheet-sizer.html](../reports/enterprise-milestone-945-thirtyfive-round-sa-cheatsheet-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-milestone-945-thirtyfive-round-sa-cheatsheet-cards.html](../reports/enterprise-milestone-945-thirtyfive-round-sa-cheatsheet-cards.html)**
> 🔗 **关联里程碑 (Related Milestones)**: [第一卷 `#920`](enterprise-milestone-920-four-pillar-master-workbench-faq.md) · [第二卷 `#930`](enterprise-milestone-930-twenty-round-grand-master-atlas-faq.md) · [第三卷 `#940`](enterprise-milestone-940-thirty-round-triple-volume-atlas-faq.md) · [6 册 H5 精学馆](../h5-academy/index.html)

![Milestone #945 35-Round SA Master Cheat-Sheet & 560th H5 Summary](../../assets/svg/enterprise-milestone-945-thirtyfive-round-sa-cheatsheet-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 第 `#945` 篇指南 & 第 `560` 套 H5 里程碑）

随着 **Round 35（`#945`）** 落地，仓库正式达成 **全库 `947` 篇中英双语架构选型指南（`#001–#945` + `2` 篇旗舰架构报告）、`560` 套零外部依赖交互式 H5 精读页（`docs/h5/` & `docs/h5-academy/`）、`1,879` 套交互式容量计算器与 7-Card 视觉报告，以及 `951` 套可一键复核的 Python 定量模型**！

为了方便你在晚上回家或去见企业客户汇报前 **“3 分钟速查核心公式、10 分钟自测检验吸收效果”**，本篇将今晚全部 **35 轮深度专题（`#911–#945`，涵盖第 `526–560` 套 H5）** 浓缩为 **四大核心研究重心的一页纸速查表（Master Cheat-Sheet）**：

1. **🚀 重心一：大模型推理性能优化与并行切分架构（`#911, #912, #919, #921–#928, #931, #932, #938, #941–#943`）**：
   - **PD 分离边界与昼夜弹性配比**：`≤16 GPU` 或无 RDMA 用共池 `Chunked Prefill=2048`；`≥16 GPU & I≥4K` 必用 **弹性 PD 分离（`12P + 8 Flex (25% 双模 200ms 零重载切换) + 12D = 32×H200`）**，配合 `80%` 前缀缓存 + `MLA FP8 (35.14 KB/tok)` 将跨机 KV 流量压至 **`35.1 GB/s`**（暴露仅 `0.38 ms`，`P99 ITL = 11.4 ms`）；
   - **总参数 vs. 激活参数与四大并行**：总参数 $P_{\text{total}}$ 定显存水位，激活参数 $P_{\text{active}}$ 定单流 `TPOT`（半节点 `4×H200` 跑 `Qwen3-235B-A22B` 达 `4.6 ms` TPOT，比 `70B Dense` 快 `1.91×`）；**严禁跨机 `TP>8`**，多机 `671B MoE` 必用 **`Attention DP = 32 × Expert EP = 32` + `DeepEP` + `EPLB`（每卡 `+2.4 GB` 预留 `+1` 冗余热门专家槽位，偏斜从 `3.80×` 压至 `1.08×`）**；
   - **投机解码、量化与静态置顶缓存**：`B ≤ 48` 开启 `0GB PLD` ($\alpha=0.84, 2.98\text{ tok/step}$) / 原生 `MTP` ($\alpha=0.81$) 将在途 KV 槽位砍掉 **`-59.1%`**；`B > 24` 高并发选 **`128×128 Block-FP8`**（比 `W4A16 AWQ` 快 `+32%`）或 **`Blackwell NVFP4`**；四段式静态置顶 Prompt + `CacheBlend` 将 `24K` 有效 KV 复用率从 `14.5%` 推升至 **`89.4%`**（`TTFT = 210 ms`）。
2. **🌐 重心二：智算高速互联网络（`#913, #924, #933, #944`）**：
   - **Scale-Up vs. Scale-Out**：机内 `NVLink 4 (900 GB/s)` / `NVLink 5 & NVL72 (1,800 GB/s)` 跑 `TP`；跨机 `400G/800G IB & RoCEv2` 跑 `DP/FSDP2`、`DeepEP` 与 `PD KV RDMA`；
   - **`GPUDirect RDMA` 零拷贝与无损流控水线**：进 BIOS 关 `PCIe ACS` 保住 `PIX` 零拷贝（`46.8 GB/s busbw`，比 `ACS=On` 的 `12.8 GB/s` 快 `3.66×`）；严守 $\text{ECN } K_{\min}(150\text{KB}) \ll K_{\max}(600\text{KB}) \ll \text{PFC } X_{\text{off}}(1,250\text{KB})$ + `200ms Watchdog`；
   - **破解 `99.76%` 大象流 ECMP 哈希碰撞**：采用 **`Flowlet DLB (42.4 GB/s)`** 或 **`Spectrum-X / UEC` 逐包自适应喷洒 + `ConnectX-7/8` 网卡硬件乱序直写（`47.2 GB/s busbw / 94.4%` 线速）**，配合两层 `8-Rail + NCCL PXN` 省 `-46.9%` 网络 BOM。
3. **📐 重心三：GPU 容量估算（Sizer）、TPM/TPS/PTU 换算与评估指标体系（`#914, #915, #929, #934, #935`）**：
   - **Little's Law 与三道水位线定律**：先算 $\text{E2EL} = \text{TTFT} + O \times \text{TPOT}$ 与在途并发 $B_{\text{active}} = \text{QPS} \times \text{E2EL}$，再取 **$N_{\text{GPU}} = \max(N_{\text{VRAM}}, N_{\text{BW}}, N_{\text{Compute}})$**（严守 `85%` HBM 准入线与 `ρ = 82%` Goodput 帕累托拐点）；
   - **云端 PTU 加权折算**：$\text{TPM}_{\text{weighted}} = 60 \times \text{QPS} \times [I(0.2 h_{\text{cache}} + 1 - h_{\text{cache}}) + 4O]$，`80%` 前缀缓存直接省去 **`-56.5%` 云端 PTU**；
   - **拒绝均值 `TPOT` 假绿，严守 Token 级 `P99 ITL` 与 `Goodput`**：通过 `X-Accel-Buffering: no` + `25ms/3-Tok` 帧控 + `<5ms` 断连早停，将客户端 `P99 ITL` 从 `480 ms` 压至 **`12.8 ms`**，`Goodput` 达 **`99.6%`（`$0.023/1M`）**。
4. **⚖️ 重心四：企业 AI 平台端到端选型、AI Gateway 与 2026 突破雷达（`#916–#918, #936, #937, #939`）**：
   - **全口径双成本拐点（含 `$0.96M/3年` SRE）**：`u < 26%` 选 `PAYGO`、`26% ≤ u ≤ 58%` 选 `PTU + 溢出`、`u > 58% & >4.6B Tok/月` 选 `自建 K8s P80 基荷 (93.2% 面积) + 6.8% PAYGO 削峰 + 夜间潮汐回填`；
   - **南北/东西双层网关**：南北向 `Azure APIM / Higress` + 东西向 `Envoy AI Gateway + K8s GIE EPP`（多副本 Prefix 命中率从 `21.5%` 恢复至 **`88.2%`**，C++ 流式抖动 **`+0.8 ms`**）+ `2×L40S` 双门禁语义缓存（`0.0%` 串味）；
   - **两阶段升级路线图**：先执行 **Phase 1 `$0 CapEx` 纯软件三件套（`vLLM V1/SGLang` + `K8s GIE` + `Dynamo PD`）在 2 周内释放 `56.2%` 存量 GPU**！

---

## 📊 二、今晚 35 轮（`#911–#945`）四卷全栈成果汇总表（35-Round Grand Ledger）

| 卷册与章节范围 | 覆盖专题域 | 未优化基线规模与 3 年 TCO | 架构师精算后规模与 3 年 TCO | 累计释放 GPU 与 3 年净省 |
| :--- | :--- | :--- | :--- | :--- |
| **📘 第一卷 (`#911–#920` · H5 `#526–#535`)** | 四大基础支柱（PD、并行、RDMA、三道水位线、PTU、网关、雷达、`<think>`） | `788 GPUs` (`$57.48M`) | **`256 GPUs` (`$17.35M`)** | **释放 `532` 卡 (`-$40.13M / -69.8%`)** |
| **📗 第二卷 (`#921–#930` · H5 `#536–#545`)** | 异构舰队与治理（`H100→H200`、`2D USP`、DDR5 换出、`NVL72`、VLM `EPD`、`AIPerf`） | `760 GPUs` (`$54.72M`) | **`240 GPUs` (`$17.65M`)** | **释放 `520` 卡 (`-$37.07M / -67.7%`)** |
| **📙 第三卷 (`#931–#940` · H5 `#546–#555`)** | 深度手算沙盘（`25% Flex` PD、模型家族、五场景 SLA、量化 `B=24`、`$0` 软件路线） | `760 GPUs` (`$59.81M`) | **`242 GPUs` (`$20.57M`)** | **释放 `518` 卡 (`-$39.24M / -65.6%`)** |
| **📕 第四卷 (`#941–#945` · H5 `#556–#560`)** | 极致加速与无损网络（`PLD/MTP/EAGLE-3`、`CacheBlend`、`EPLB`、`Packet Spraying OoO`） | `320 GPUs` (`$23.04M`) | **`92 GPUs` (`$6.63M`)** | **释放 `228` 卡 (`-$16.41M / -71.2%`)** |
| **🏆 今晚 35 轮大满贯总计 (`#911–#945`)** | **全库达 `947` 篇双语指南 · `560` 套交互式 H5 · `1,879` 套 Sizer/卡 · `951` 套模型** | **`2,628 GPUs` (`$195.05M`)** | **`830 GPUs` (`$62.20M`)** | **释放 `1,798` 张 GPU (`-68.4%`) · 净省 `-$132.85M (-68.1%)`** |
