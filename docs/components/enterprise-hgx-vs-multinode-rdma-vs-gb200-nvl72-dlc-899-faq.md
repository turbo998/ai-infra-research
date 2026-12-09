# 企业级单机 8 卡 `HGX (H200/B200)` vs. 多机 `RDMA` vs. 机柜级铜背板超节点（`NVIDIA GB200/GB300 NVL72`）选型、`>45kW` 冷板液冷红线与双 36 卡 `IMEX` 容灾隔离指南（`#899`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-899-faq.en.md`)](enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-899-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#514`)**: **[打开 8卡 HGX vs. 多机 RDMA vs. 72卡 NVL72 超节点、45kW 液冷红线与单 Token TCO H5 沙盘](../h5/hgx-vs-multinode-rdma-vs-gb200-nvl72-899-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-899-sizer.html](../reports/enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-899-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-899-cards.html](../reports/enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-899-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [TP/PP/DP/EP 并行与投机解码 (`#891`)](enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-faq.md) · [NVLink vs. IB/RoCEv2 网络 (`#892`)](enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-faq.md) · [异构 GPU 集群角色分工 (`#896`)](enterprise-heterogeneous-gpu-b200-h200-h100-l40s-mi325x-pd-896-faq.md)

![Enterprise 8-GPU HGX vs Multi-Node RDMA vs GB200 NVL72 Supernode Summary](../../assets/svg/enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-899-faq-summary.svg)

---

## 📌 核心结论速览（Executive Summary）

当企业部署满血 `DeepSeek-V3/R1 671B` 或 `1T+` 万亿参数稀疏 MoE 大模型时，架构师面临最重大的硬件基础设施抉择：**“继续买标准风冷/混合机房能装下的 8 卡 `HGX H200 / B200` 服务器用 `400G/800G RDMA` 拼集群，还是直接采购整机柜 72 卡铜背板超节点 `NVIDIA GB200 / GB300 NVL72`？”**

1. **打破“8 卡机箱边界”的 `18×` 物理红利**：
   - 在传统 8 卡 `HGX` 服务器中，机箱内 8 张卡享有 `900–1,800 GB/s` NVLink 带宽；但**一旦跨出第 8 张卡，第 9 张卡必须走 `400G/800G` 光模块 RDMA（`50–100 GB/s`），带宽瞬间暴跌 `18 倍`**！对于需要 `EP=32/64` 全网 `All-to-All` 的超大 MoE 模型，跨机 RDMA 每步 `All-to-All` 耗时约 `480 μs`；
   - **`GB200 NVL72` 机柜级超节点** 通过 5,000+ 根无源铜缆背板（`NVLink Spine`）将 **72 颗 B200 GPU（`13.5 TB HBM3e` 总显存，`130 TB/s` 机柜内总带宽）** 连成一个无阻塞的单一 NVLink 5 域（单卡 `1,800 GB/s`），将 `EP=36/72` 的 `All-to-All` 延迟从 `480 μs` 压降至 **`34 μs`（快 `14.12×`）**，叠加硬件 `NVFP4` 与 `Grace CPU LPDDR5X` 高速 KV 扩展，单卡有效吞吐高达 **`8,450 tok/s/GPU`（是跨机 H200 的 `4.57×`）**！
2. **机房物理硬约束：`45 kW / 机柜` 是风冷与冷板直液冷（DLC）的绝对分水岭**：
   - **传统存量机房（单柜供电 `< 20–45 kW`，无 CDU 液冷管路）**：**绝对禁止强上 `NVL72`（单柜功耗高达 `120–132 kW`）**！应首选 **8 卡风冷 `HGX H200` / `MI325X`**（单台 `10.2–12 kW`）配合 **`#891` `DeepEP` 双微批重叠**，免除动辄 `$400万+` 的机房砸墙改液冷工程与 9 个月工期延误。
   - **新建高密智算中心（单柜支持 `132 kW` 冷板液冷 DLC，`PUE ≈ 1.11`）**：在 `1,200 QPS` 超高并发 MoE 负载下，部署 **半机柜/整机柜 `36× GB200`（`NVL72` 双 36 卡容灾域）** 可替代 `128× H200`（16 台服务器），**3 年总 TCO 从 `$9.22M` 压降至 `$3.62M`（净省 `$5.60M / -60.7%`）**！
3. **生产防爆炸半径铁律：严禁把 `NVL72` 配成单一 72 卡 `IMEX` 故障域！**
   - 72 颗 GPU 共享同一套铜背板与液冷支路，若配置为单个 72 卡 `EP=72` 域，任意 1 颗 GPU 触发 `Xid 74 (NVLink)` 或单块 Compute Tray 维护，整柜 72 张卡全部停摆！生产必须通过 **NVIDIA `IMEX`（Internode Memory Exchange）与 `NMX-C` 切分为两个独立的 `36-GPU Clique`（`2 × 36×GB200` 故障隔离域）**，实现单域故障零中断切换。

| 核心对比维度（`1,200 QPS @ 671B/1T MoE` 高吞吐生产推理） | 方案 A：16 台双机跨节点 `TP=8×PP=2`（`128× H200` 风冷） | 方案 B：4 台单机高显存节点（`32× MI325X` / `H200 DeepEP`） | ✅ 方案 C（液冷旗舰）：`36× GB200`（`NVL72` 双 36 卡 Clique + `NVFP4` + `132kW DLC`） | 架构师决策依据 |
| :--- | :--- | :--- | :--- | :--- |
| **Scale-Up 统一显存域规模** | `8 GPU = 1.13 TB`（跨出 8 卡带宽跌 `18×`） | `8 GPU = 2.05 TB (MI325X)` | **`72 GPU = 13.5 TB HBM3e`（铜背板全互连 `1.8 TB/s/GPU`）** | **显存域扩大 `12×`，带宽翻倍** |
| **MoE `All-to-All` 单步通信耗时** | `480.0 μs`（跨机 `400G RDMA`） | `110.0 μs`（双微批重叠后暴露） | **`34.0 μs`（铜背板 NVLink 5 硬件直通，快 `14.12×`）** | **彻底消除跨机通信墙** |
| **流式 `P99 ITL` 与单卡有效吞吐** | `16.4 ms` / `1,850 tok/s/GPU` | `11.2 ms` / `4,610 tok/s/GPU` | **`6.8 ms`（`>145 tok/s/流`）/ `8,450 tok/s/GPU`（提升 `4.57×`）** | **极致低延迟与高单卡产出** |
| **机房供电液冷要求与 PUE** | `10.5 kW/台`（标准风冷 `PUE 1.42`） | `12–16 kW/台`（风冷/后门热交换） | **`120–132 kW/柜`（必须冷板直液冷 `DLC`，`PUE 1.11` 省电 `-21.8%`）** | **`45 kW/柜` 为风/液冷硬边界** |
| **所需卡数与 3 年全包 TCO（含电费）** | `128× H200`（**`$9.22M`**） | `48× H200`（`$3.98M`） | **`36× GB200`（`$3.62M`）** | **比传统多机 H200 净省 `$5.60M (-60.7%)`** |

---

## Q1：什么时候坚守 8 卡 `HGX H200/B200`，什么时候必须上机柜级 `GB200 NVL72`？

```mermaid
flowchart TD
    Start["企业大模型集群硬件形态选型 (HGX 8-GPU vs. GB200 NVL72)"] --> DC{"机房单机柜供电上限与液冷条件?"}
    DC -->|"< 45 kW / 机柜 或 存量风冷机房 (无 CDU 液冷管路)"| HGX["首选：标准 8 卡 HGX H200 / MI325X / 风冷 B200<br/>• 单机 10.2–15 kW，30 天极速上架投产<br/>• 搭配 8-Rail 400G RoCEv2 + DeepEP 双微批重叠"]
    DC -->|"≥ 120–135 kW / 机柜 且具备冷板直液冷 (DLC + CDU)"| Model{"核心主力模型规模与并发量级?"}
    Model -->|"≤ 70B Dense 模型 或 中小并发 (<300 QPS)"| HGX2["首选：8 卡 HGX B200 / H200<br/>• 70B 在单机 4–8 卡 NVLink 内已 100% 闭环，无需跨机柜铜背板"]
    Model -->|"671B–1T+ 超大稀疏 MoE 且高并发 (≥800 QPS)<br/>或万卡同步预训练 / RL 后训练"| NVL["首选：机柜级 GB200 / GB300 NVL72 超节点<br/>• 72 卡 1.8 TB/s 铜背板将 EP All-to-All 压至 34 μs<br/>• 强制切分双 36-GPU IMEX 容灾域防整柜单点故障!"]
```

---

## ✅ 生产落地核对清单（SA Production Readiness Checklist）

- [ ] **机房单柜功率红线核查**：单柜 `< 45 kW` 严禁采购液冷超节点；采购 `GB200 NVL72` 前必须落实 **`132 kW/柜` 双路供电、CDU（冷量分配单元）N+1 冗余与机房楼板承重（`≥ 1,800 kg/柜`）**；
- [ ] **强制划分双 36 卡 `IMEX` 故障隔离域**：通过 `NMX-C` 与 Kubernetes `DRA` 将单柜 72 卡划分为 **2 个独立的 `36×GB200` 域**，任何单 tray 故障爆炸半径控制在 `50%` 机柜以内；
- [ ] **利用 `Grace CPU` 480GB LPDDR5X（`546 GB/s NVLink-C2C`）作为零 PCIe 瓶颈的超高速二级 KV 缓存池**。
