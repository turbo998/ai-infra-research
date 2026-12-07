# 企业级单机 8 卡 `HGX H200/B200` vs. 多机 `RDMA` 集群 vs. 机柜级铜背板超节点（`NVIDIA GB200/GB300 NVL72`）选型、供电液冷红线（`>45kW DLC`）与单 Token TCO 精算指南（#854）

> **核心结论（3 分钟速读版）**：当企业规划 **`1,200 QPS` 超大规模稀疏 MoE 生产推理集群（`DeepSeek-V3/R1 671B` 或 `1T+` 万亿参数模型）** 时，核心架构分水岭在于**“是否突破单机 8 卡 NVLink 边界”**与**“机房单柜供电液冷条件”**：在传统的 `8` 卡 `HGX H200` 服务器上，机内 NVLink 带宽高达 `900 GB/s`，但一旦跨出 8 卡机箱做 `EP=32/64` 专家并行，带宽瞬间暴跌 `18×` 至 `50 GB/s` 的 `400G RDMA` 网卡，导致每层跨机 `All-to-All` 耗时长达 `480 μs`、单卡吞吐仅 `1,850 tok/s`，需堆砌 **`128× H200`（16 台节点，3 年 TCO `$9.22M`）**。而在具备 **`>45 kW/柜` 冷板液冷（`DLC, PUE 1.11`）** 条件的新建智算中心，采用 **机柜级铜背板超节点（`NVIDIA GB200 / GB300 NVL72`：将 `72` 张 Blackwell GPU 通过 `0W` 无源铜背板组成单一 `1.8 TB/s/卡`、总计 `130 TB/s` 的全互连 `MNNVL` 超大域）**，可将 `EP=36/72` 的 `All-to-All` 通信全部收拢在机柜铜背板内，单层通信从 `480 μs` 骤降至 **`34 μs`（提速 `14.12×`）**，叠加硬件 `NVFP4` 与 `17 TB Grace LPDDR5X C2C` 内存池，使单卡有效吞吐飙升 **`4.57×`（`1,850 → 8,450 tok/s`）**，`P99 ITL` 压至 **`6.8 ms`**，总规模从 `128× H200` 缩减至 **`36× GB200`（半柜 `2×18` 独立故障域，3 年总 TCO `$3.62M`，净省 `$5.60M / -60.7%`）**！

![企业级单机 8卡 HGX vs 多机 RDMA vs 机柜级 GB200 NVL72 超节点与液冷 TCO 精算图](../../assets/svg/enterprise-hgx-h200-b200-vs-multinode-rdma-vs-gb200-nvl72-dlc-tco-sizer-faq-summary.svg)

---

## 一、核心结论卡片：三大硬件形态与机房供电液冷选型矩阵（Architect's Hardware Matrix）

| 评估维度 | 📘 形态 A：单机 8 卡 `HGX H200 / B200` | ⚖️ 形态 B：多机 `8-Rail RoCEv2/IB` 集群 | ✅ 形态 C：机柜超节点 `GB200 / GB300 NVL72` | 架构师选型分水岭与红线 |
| :--- | :--- | :--- | :--- | :--- |
| **NVLink 全互连域大小** | `8 GPUs`（`1.13 TB` H200 / `1.54 TB` B200） | 每 `8 GPUs` 一个孤岛，跨机走 `50 GB/s` RDMA | **`72 GPUs`（`13.8 TB` HBM3e + `17 TB` Grace C2C）** | 72 卡铜背板把跨机 RDMA 变成机柜内 NVLink 5！ |
| **MoE `EP=32/36` 每层 All-to-All** | 单机装不下 `EP=32` 高并发 KV | `480 μs / 层`（受限于跨机网卡带宽与延迟） | **`34 μs / 层`（`1.8 TB/s` 铜背板，提速 `14.12×`！）** | 彻底消除万亿 MoE 的跨机通信墙 |
| **单柜功耗与散热强制红线** | `10.2–14.5 kW / 台`（支持传统风冷或背门液冷） | 单柜放 2–3 台（`25–42 kW`，风冷/RDHx 极限） | **`120–132 kW / 柜`（强制要求冷板直液冷 `DLC`，`PUE 1.11`）** | **铁律：单柜 `>45 kW` 严禁强上风冷！** |
| **单卡吞吐与流式延迟 (`671B`)** | `3,800 tok/s`（受限于单机并发批次） | `1,850 tok/s` · `P99 ITL = 13.8 ms` | **`8,450 tok/s`（`4.57×`）· `P99 ITL = 6.8 ms`** | 速度与单卡能效双冠王 |
| **1,200 QPS 规模与 3 年 TCO** | 多套独立 8 卡副本（`$4.90M`） | **`128× H200`（`$9.22M`）** | **`36× GB200`（半柜双 `IMEX` 容灾域，`$3.62M`，省 `-$5.60M`）** | **3 年净省 `$5.60M`（`-60.7%`）** |

---

## 二、灵魂拷问 Q&A（Cloud & AI Solution Architect 选型必答）

### Q1：什么情况下企业应该选“单机 8 卡 `HGX H200 / B200`”，什么情况下才应该上“机柜级 `GB200 NVL72` 超节点”？
* **三阶工程选型决策树（切忌盲目跟风或固步自封）**：
  1. **首选单机 8 卡 `HGX H200 / B200` 的三大场景**：① 企业机房为传统风冷机柜（单柜供电 `<35 kW`，不具备冷板液冷 CDU 管路改造条件）；② 主力模型为 **`Llama-70B / Qwen-72B`、`405B Dense` 或中低并发（`<300 QPS`）的 `DeepSeek-671B FP8/NVFP4`**（单台 `8× H200 1,128GB` 或 `8× B200 1,536GB` 即可在机内 NVLink 完整装下整座模型，完全不需要跨机通信！）；③ 要求以 8 卡为最小故障域做敏捷渐进式扩容。
  2. **果断上机柜级 `GB200 / GB300 NVL72` 超节点的场景**：① 承载 **`≥500–5,000 QPS` 的 `671B–2T` 超大规模稀疏 MoE 推理池** 或千卡预训练/RL 后训练；② 机房具备（或租用云端/托管商）**`130kW+` 冷板直液冷（DLC）机柜**——此时 `NVL72` 利用无源铜背板消除了昂贵的光模块，将 `EP=36/72` 的单卡吞吐拉升 **`4.57×`**，单 Token 成本压至全行业最低！

### Q2：`NVL72` 把 72 张卡放在同一个液冷机柜里，万一单根分液管或单个 Compute Tray 故障，如何防止整柜 72 张卡“团灭”？
* **双 `36-GPU` 独立 `IMEX` 与 `NMX-C` 故障隔离域设计**：
  - 严禁把单台 `NVL72` 跑成单一不可切分的 `72` 卡裸实例！
  - 在生产 Kubernetes（`Kueue TAS + DRA`）与 `NVLink Fabric Manager (NMX-C)` 中，将整柜切分为 **2 个独立的 `36-GPU`（9 个双卡 Tray）子超节点实例（Sub-Clique Fault Domains）**，每个实例绑定独立的 `IMEX (Internode Memory Exchange)` 通道，并在机房配电/液冷侧配置 **双路 A/B 冗余母线槽与双泵热备 CDU**——即使单个 Tray 触发硬件 `XID` 隔离，也只需摘除该 Tray 并在其余子域继续承接流量，实现高密超节点与 `99.99%` 高可用的兼得！

---

## 三、配套交互式学习与精算工具（Interactive Lab & Sizers）

- 📱 **第 469 座交互式 H5 精读实验室（含 8卡 HGX vs 多机 RDMA vs 72卡铜背板 MNNVL 带宽时延对比 SVG 图 + 机房供电液冷红线计算器）**：[单机 8卡 HGX vs 多机 RDMA vs GB200 NVL72 超节点与液冷 TCO 沙盘（`docs/h5/hgx-h200-b200-vs-multinode-rdma-vs-nvl72-dlc-lab.html`）](../h5/hgx-h200-b200-vs-multinode-rdma-vs-nvl72-dlc-lab.html)
- 🧮 **独立生产级 HTML 容量精算器**：[HGX vs Multi-Node RDMA vs NVL72 Sizer（`docs/reports/enterprise-hgx-h200-b200-vs-multinode-rdma-vs-gb200-nvl72-dlc-tco-sizer.html`）](../reports/enterprise-hgx-h200-b200-vs-multinode-rdma-vs-gb200-nvl72-dlc-tco-sizer.html)
- 📊 **7-Card 4:5 架构测评简报**：[7-Card Visual Deck（`docs/reports/enterprise-hgx-h200-b200-vs-multinode-rdma-vs-gb200-nvl72-dlc-tco-sizer-cards.html`）](../reports/enterprise-hgx-h200-b200-vs-multinode-rdma-vs-gb200-nvl72-dlc-tco-sizer-cards.html)
- 🐍 **可复现 Python 精算模型**：[`experiments/enterprise_hgx_h200_b200_vs_multinode_rdma_vs_gb200_nvl72_dlc_tco_sizer/run.py`](../../experiments/enterprise_hgx_h200_b200_vs_multinode_rdma_vs_gb200_nvl72_dlc_tco_sizer/run.py)
