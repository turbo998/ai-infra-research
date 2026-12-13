# 企业级 8 卡 `HGX (H200/B200)` vs. 多机 `RDMA` vs. 机柜级超节点（`GB200 / GB300 NVL72`）选型边界、单柜 `>45kW` 冷板液冷（`DLC`）分水岭与双 36 卡 `IMEX` 故障域隔离精算指南（`#924`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-imex-924-faq.en.md`)](enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-imex-924-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#539`)**: **[打开 8卡 HGX vs. 多机 RDMA vs. GB200 NVL72 超节点、>45kW 液冷与 IMEX 故障域沙盘 H5](../h5/hgx-vs-multinode-rdma-vs-gb200-nvl72-924-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-imex-924-sizer.html](../reports/enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-imex-924-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-imex-924-cards.html](../reports/enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-imex-924-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [NVLink vs. IB/RoCEv2 智算网络 (`#913`)](enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-faq.md) · [四大并行与 MoE EP (`#912`)](enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-faq.md)

![Enterprise HGX vs Multi-Node RDMA vs GB200 NVL72 Supernode Summary](../../assets/svg/enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-imex-924-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟定准买 8 卡服务器还是买 72 卡整机柜）

面对 `NVIDIA HGX H200/B200`（传统 8 卡风冷/液冷服务器）与 `GB200 / GB300 NVL72`（72 卡整机柜铜背板液冷超节点），架构师必须同时从 **① 通信带宽、② 机房供电液冷门槛、③ 硬件故障爆炸半径（Blast Radius）** 三个维度做出选型：

1. **为什么在 `671B / 1T+` 超大稀疏 MoE 高并发下，半柜 `36× GB200 (NVL72)` 能顶替 `128× H200`（16 台 8 卡机）？**
   - 在传统 8 卡 `HGX` 上跑 `EP=32/64` MoE，跨机器的专家 `All-to-All` 必须走 `400G RDMA` 网卡（单卡仅 `50 GB/s`，耗时 `480.0 μs`）；
   - 而在 **`GB200 NVL72`** 机柜内，`72` 张 GPU 通过无源铜缆背板（`5,000+` 根同轴铜线，0 光模块！）直连 18 颗 NVSwitch，提供每卡 **`1.8 TB/s`（整柜 `130 TB/s`）** 的 `NVLink 5` 带宽（比 400G RDMA 快 **`36 倍`**！），将 MoE `All-to-All` 延迟从 `480.0 μs` 压至 **`34.0 μs`（提速 `14.12×`）**；叠加硬件原生 `NVFP4`（`9,000 TFLOPS`），使单卡有效吞吐飙升 **`4.57×`（`1,850 → 8,450 tok/s/GPU`）**！在 `1,200 QPS @ 671B MoE` 下，仅需 **`36× GB200`（`$3.62M`）** 即可替代 `128× H200`（`$9.22M`，**3 年净省 `$5.60M / -60.7%`**）！
2. **机房物理分水岭：单机柜功率 `> 45 kW` 必须强制切换冷板式直接液冷（`Direct-to-Chip DLC`）！**
   - **`<= 20 kW/柜`（传统存量 IDC）**：只能放 1 台 `10.5 kW` 的 8 卡风冷 `HGX`（严禁强塞 `NVL72`）；
   - **`20–45 kW/柜`**：可采用背门热交换器（`RDHx`）风液混合过渡；
   - **`> 45 kW/柜`（如 `132 kW` 的 `GB200 NVL72`）**：已突破空气比热容物理极限，必须配套 **`CDU` 冷板液冷回路**，顺带将机房 `PUE` 从风冷的 `1.48` 压至 **`1.11`（省去 `25%` 空调附加电费）**。
3. **高可用保命法则：严禁把整台 `NVL72` 配成单一 72 卡域！必须切分为“双 `36` 卡独立 `IMEX` 故障域（Dual-36-GPU Cliques）”**：
   - 如果把 72 张卡绑死在同一个 `NVLink Fabric Manager / IMEX` 内存导入导出通道内，**任何 1 张 GPU 发生不可纠正的 `Xid 79 / 119` 总线掉卡，都会导致整柜 72 张卡同时挂起重启（爆炸半径 `100%`）**；
   - 将单柜划分为 **上下两个独立的 `36` 卡 `IMEX` 故障域（每个域仍有 `6.7 TB` HBM3e，绰绰有余装下 `671B/1T MoE`）**，单卡硬件故障时另一半 `36` 卡 `100%` 零中断继续服务，将爆炸半径直接砍半！

| 核心评估维度（`1,200 QPS @ 671B/1T MoE`） | 🏢 传统单机 `8× HGX`（风冷 `<20kW`） | 🌐 多机 `16×8卡 H200`（`400G RDMA` 互联） | ✅ **机柜超节点 `GB200 NVL72`（双 `36` 卡 `IMEX` + `132kW DLC`）** | 架构师选型结论 |
| :--- | :--- | :--- | :--- | :--- |
| **Scale-Up 统一显存域大小与单卡带宽** | `8` 卡（`1.13 TB`）· `900 GB/s` | 跨机退化为 `50 GB/s` RDMA | **`36 / 72` 卡（`6.7–13.5 TB`）· `1,800 GB/s` 铜背板** | **跨节点带宽跃升 `36×`** |
| **MoE 跨卡 `All-to-All` 延迟 & 单卡吞吐** | 装不下满血大 EP | `480.0 μs` / `1,850 tok/s/GPU` | **`34.0 μs`（快 `14.12×`） / `8,450 tok/s/GPU`（高 `4.57×`）** | **彻底消除跨机光模块瓶颈** |
| **单柜供电、制冷方式与机房 `PUE`** | `10.5 kW` 风冷（`PUE 1.48`） | `35–42 kW` 风液混合（`PUE 1.35`） | **`132 kW` 冷板液冷 `DLC`（`PUE 1.11`，省电 `-25%`）** | **`>45kW` 强制上冷板液冷** |
| **单卡 Xid 硬件故障爆炸半径** | `8` 卡（单节点） | `16–32` 卡（跨机 EP 组） | **`36` 卡（通过 `NMX-C + K8s DRA` 隔离双 `36` 卡 `IMEX` 域）** | **爆炸半径从 `72` 卡腰斩至 `36` 卡** |
| **满足 `1,200 QPS` 所需卡数与 3 年 TCO** | — | `128× H200`（`$9.22M`） | **`36× GB200`（半柜，`$3.62M`）** | **3 年净省 `$5.60M (-60.7%)`** |

---

## 🏗️ 二、`GB200 NVL72` 铜背板超节点与“双 36 卡 IMEX 故障域”高可用架构图

```mermaid
flowchart TB
    subgraph Rack["GB200 NVL72 液冷整机柜 (132 kW · CDU 冷板液冷 PUE 1.11 · 5000+ 无源铜缆背板)"]
        subgraph CliqueA["独立故障域 A (IMEX Channel #1 · Compute Tray 1–9 · 共 36× GB200)"]
            CA["36× GB200 (6,768 GB HBM3e · 1.8 TB/s NVLink 5)<br/>运行独立 671B/1T MoE 实例 (Attention DP=36 × Expert EP=36)<br/>All-to-All 仅 34 μs · 单卡吞吐 8,450 tok/s"]
        end

        subgraph CliqueB["独立故障域 B (IMEX Channel #2 · Compute Tray 10–18 · 共 36× GB200)"]
            CB["36× GB200 (6,768 GB HBM3e · 1.8 TB/s NVLink 5)<br/>与域 A 物理隔离 NVLink Fabric Manager 分区!<br/>若域 A 发生单卡 Xid 故障，域 B 100% 零感知继续承载线上流量!"]
        end
    end

    CDU["机房双路冗余 CDU 液冷分配单元 (>45kW 强制 DLC · 漏液传感秒级关断)"] --> Rack
```

---

## ✅ 三、生产落地核对清单（SA Pre-Production Checklist）

- [ ] **先看机房单柜供电与液冷条件再定硬件形态**：存量 `< 35 kW` 风冷机房选 **`8 卡 HGX (H200 / MI325X)`**；具备 `> 45 kW`（`132 kW`）冷板液冷机房且跑高并发超大 MoE 时首选 **`GB200 / GB300 NVL72`**；
- [ ] **在 `NVL72` 上强制通过 `NMX-C` 与 `K8s DRA` 切分 `2× 36 卡`（或 `4× 18 卡`）独立 `IMEX` 故障域**，严禁裸跑全柜单一 72 卡故障域；
- [ ] **验收机柜液冷时必须测试 CDU 双泵切换与单托盘盲插快换接头的零滴漏保护**。
