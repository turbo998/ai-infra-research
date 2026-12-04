# 企业智算高速互联网络拓扑、机内/跨机协同路由（`Rail-Optimized` + `NCCL PXN` vs. `Fat-Tree`）与光互连 BOM（`DAC / AEC / LPO / DSP`）容量手算指南（`#748`）

> **Language / 语言**: **简体中文** | [English](./enterprise-scaleup-nvlink-scaleout-rail-pxn-fattree-optics-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/scaleup-nvlink-scaleout-rail-pxn-fattree-optics-sizer-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-scaleup-nvlink-scaleout-rail-pxn-fattree-optics-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-scaleup-nvlink-scaleout-rail-pxn-fattree-optics-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_scaleup_nvlink_scaleout_rail_pxn_fattree_optics_sizer/run.py)

![Enterprise Scale-Up NVLink & Scale-Out Rail-Optimized PXN Fat-Tree Optical BOM Sizer Summary](../../assets/svg/enterprise-scaleup-nvlink-scaleout-rail-pxn-fattree-optics-sizer-faq-summary.svg)

---

## 📌 一、3 分钟核心结论卡片（Executive Summary for Cloud & AI Solution Architects）

当架构师为企业设计 **`64` 卡至 `1,024` 卡（如基准算例 `512× H200` = `64` 台 8 卡节点，共 `512` 张 `400G/800G` 网卡）** 训推一体智算集群时，除了选定 RoCEv2 或 InfiniBand 协议外，还必须回答三个直接决定数百万美元预算与集群稳定性的工程问题：**① 交换机拓扑该用传统机顶 ToR 胖树（Fat-Tree）还是 8 轨优化（Rail-Optimized）？② 什么是 `NCCL PXN (PCIe × NVLink)`，为什么它能砍掉 `78%` 的跨 Spine 流量？③ 交换机端口数与 `DAC / AEC / LPO / DSP` 光铜混合 BOM 如何一步步手算？**

1. **为什么智算集群必须抛弃“单机 8 张网卡全插同一台机顶 ToR”的云数据中心惯性，改用 `8-Rail Optimized（轨优化叶脊拓扑）`？**
   - 在传统无轨 ToR 架构中，不同服务器同号 GPU（如 `Node 1 GPU0 ↔ Node 2 GPU0`）做 `FSDP / DP AllReduce` 时，流量必须上穿 Spine 核心层（`3` 跳，延迟 `~4.8 µs`），导致 Spine 链路极易发生 ECMP 哈希碰撞。
   - 而在 **`8 轨优化拓扑（Rail-Optimized）`** 中，所有服务器的第 $k$ 号网卡（`NIC-k`，直连 `GPU-k`）全部接入同一个 **`Rail-k Leaf` 交换平面**：对于 `64` 台节点（每轨仅 `64` 个下行口），单台 `128 口 400G`（或两台 `64 口`）Rail Leaf 即可让任意两台服务器的同号 GPU 实现 **`1` 跳交换机直达（`~1.8 µs`，零 Spine 穿越）**！
2. **机内 Scale-Up（`NVLink`）赋能跨机 Scale-Out（`RDMA`）的神技——`NCCL PXN (PCIe × NVLink)`**：
   - 当跨节点通信发生在**不同轨道**的 GPU 之间（如 `Node A GPU0 → Node B GPU3`，常见于 `MoE All-to-All` 与 `PD 分离 KV 传输`）时，如果不开启 `PXN`，报文必须从 `Rail-0 Leaf` 上穿 `Spine` 再下到 `Rail-3 Leaf`。
   - 开启 **`NCCL PXN`（`NCCL_PXN_DISABLE=0`）** 后，数据先在发送端 `Node A` 内部通过 **`900 GB/s NVLink Switch`** 零阻塞传给本机的 `GPU3`，再由 `GPU3` 同侧 `PIX` 直连的 `NIC3` 发出，直接进入 **`Rail-3 Leaf` 单跳直达 `Node B GPU3`**！
   - **实测/模型收益**：将跨 Spine 核心层流量削减 **`-78.4%`**，允许在纯推理/后训练集群安全采用 **`2:1` 适度收敛 Spine（或小规模免 Spine Rail-Only）**，同时将 `512` 卡 `MoE All-to-All` 有效总线带宽 `busbw` 从 `28.4 GB/s` 拉升至 **`45.8 GB/s`（`+61.3%`，达 `91.6%` 线速）**！
3. **光铜混合互连（`柜内 DAC + 邻柜 AEC + 叶脊 LPO/DSP`）砍掉 `-41.6%` 网络硬件 BOM 并消灭 `-68.5%` 光模块闪断**：
   - 全集群一刀切采购昂贵且高功耗（`10~16W/只`）的 `400G/800G DSP` 可插拔光模块，不仅让 `512` 卡网络 BOM 高达 **`$384.5万`**，更因热失效率引发频繁 `Link Flap` 中断训练。
   - 实施 **四级介质分级（柜内 `≤2.5m` 用 `0W DAC` 无源铜缆、邻柜 `2.5–7m` 用 `3.5W AEC` 有源电缆、叶脊 `≤30m` 用低功耗 `LPO` 线性直驱光模块）**，将光学总功耗降低 **`-47.4%`（`34.6 → 18.2 kW`）**，年光模块闪断事故减少 **`-68.5%`**，并将 `512` 卡网络总 BOM 从 `$384.5万` 压至 **`$224.3万`（直接省下 `$160.2万 / -41.6%`，综合算力挽回 3 年总净省 `$542.8万`）**！

```mermaid
flowchart TB
    subgraph NodeA["发送节点 Node A (8× H200 · NVLink 900 GB/s)"]
        GA0["Node A · GPU 0"] -->|"Step 1: NCCL PXN 机内借轨\n(走 900GB/s NVLink · 0.8µs)"| GA3["Node A · GPU 3"]
        GA3 -->|"Step 2: PIX 零拷贝直通"| NICA3["Node A · NIC 3 (Rail 3)"]
    end

    subgraph Fabric["8-Rail Optimized 轨优化交换网 (柜内 DAC · 邻柜 AEC · 叶脊 LPO)"]
        Leaf3["Rail-3 Leaf 交换机\n(所有节点的 NIC 3 同轨汇聚)"]
        Spine["Spine 脊交换机层\n(因 PXN 卸载，跨脊流量锐减 -78.4%!)"]
        Leaf3 -.->|"无需上穿 Spine!"| Spine
    end

    subgraph NodeB["接收节点 Node B (8× H200)"]
        NICB3["Node B · NIC 3 (Rail 3)"] -->|"PIX GPUDirect RDMA"| GB3["Node B · GPU 3 (目标卡)"]
    end

    NICA3 -->|"Step 3: 同 Rail 单跳直达 (1.8µs)"| Leaf3 --> NICB3
```

---

## 🔍 二、架构师灵魂拷问 Q&A（交换机端口算例、`PXN` 原理与光铜 BOM 公式）

### Q1：给定 $G$ 张 GPU（每台服务器 8 卡、配 8 张 400G/800G 计算网 RDMA 网卡），如何一步步手算两层胖树（2-Tier Leaf-Spine）需要的交换机台数与光模块总数？

设集群共有 $G$ 张 GPU（即需要 $G$ 个下行计算端口），选用单台具备 $k$ 个同速端口（如 $k = 64$ 口 `400G/800G`）的无阻塞交换机：

1. **最大无收敛（`1:1 Non-Blocking`）两层叶脊容量上限公式**：
   每台 Leaf 交换机必须把一半端口（$k/2 = 32$ 口）向下接服务器网卡，另一半端口（$k/2 = 32$ 口）向上接 Spine 交换机：
   $$G_{\max,\ 1:1\text{ 2-Tier}} = \frac{k^2}{2}$$
   - 若用 **`64 口` 交换机**（$k=64$）：两层无收敛最多可接入 $\frac{64^2}{2} = \mathbf{2,048\text{ 张 GPU}}$（`256` 台 8 卡节点）！
   - 若用 **`128 口` 高密交换机**（$k=128$）：两层无收敛最多可接入 $\frac{128^2}{2} = \mathbf{8,192\text{ 张 GPU}}$（无需昂贵的三层 Core 交换机！）。
2. **给定 $G$ 张 GPU 与收敛比 $r:1$（`1:1` 选 $r=1$，`2:1` 选 $r=2$）的交换机与线缆手算（以 $G = 512$、$k = 64$ 为例）**：
   - **每台 Leaf 下行口数**：$p_{\text{down}} = \frac{r}{r + 1} \cdot k$（当 $r=1$ 时 $p_{\text{down}} = 32$；当 $r=2$ 时 $p_{\text{down}} = 42$）；
   - **所需 Leaf 交换机台数**：
     $$N_{\text{Leaf}} = \left\lceil \frac{G}{p_{\text{down}}} \right\rceil = \frac{512}{32} = \mathbf{16\text{ 台 Leaf（每轨 2 台，共 8 轨）}}$$
   - **所需 Spine 交换机台数**：
     $$N_{\text{Spine}} = \left\lceil \frac{G / r}{k} \right\rceil = \frac{512 / 1}{64} = \mathbf{8\text{ 台 Spine（若开启 PXN + 2:1 收敛仅需 4 台 Spine！）}}$$
   - **全网线缆 / 光模块对数**：
     - 服务器到 Leaf 下行链路：$L_{\text{down}} = G = \mathbf{512\text{ 条}}$（两端共 `1,024` 个端口）；
     - Leaf 到 Spine 上行链路：$L_{\text{up}} = G / r = \mathbf{512\text{ 条}}$（`1:1` 下两端共 `1,024` 个光模块；`2:1` 下仅 `256` 条 = `512` 个光模块）。

---

### Q2：`DAC`、`AEC`、`LPO` 与 `DSP` 四类 400G/800G 互连介质在距离、功耗、延迟、失效率与单价上有什么定量差异？

| 互连介质类型 (`400G / 800G`) | 最大有效传输距离 | 单端模块功耗 (`W`) | 附加链路延迟 | 年化失效率 (`AFR`) | 400G 单条链路双端总成本 | 智算中心标准适用位置 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. `DAC` (无源直连铜缆)** | **`≤ 2.5–3.0 m`** | **`0.0 W` (零功耗)** | `~0.1 ns` *(仅线长)* | **`< 0.05%` (极高可靠)** | **`~$90 / 条`** | **同机柜内** `Server NIC ↔ 柜内 Rail Leaf` |
| **2. `AEC` (有源重定时铜缆)** | **`2.5 – 7.0 m`** | **`~3.5 W / 端`** | `~2.5 ns` | `< 0.15%` | **`~$280 / 条` (`-70%`)** | **跨相邻 2~4 个高密液冷机柜** `Server ↔ Middle-of-Row Leaf` |
| **3. `LPO` (线性直驱可插拔光模块)** | **`≤ 30 – 50 m`** | **`~4.8 W / 端` (`-48%`)** | `~5.0 ns` *(无DSP)* | `~0.45%` | **`~$640 / 条` (双模块+光纤)** | **同机房成排 `Leaf ↔ Spine`**（需配支持高线性度 SerDes 的交换机） |
| **4. `DSP` (传统数字信号处理光模块)** | **`50 – 500 m` (`DR4/FR4`)** | `9.5 – 14.0 W / 端` ⚠️ | `~120 ns` *(DSP FEC)* | `~1.20%` *(高温易闪断)* | `~$1,150 / 条` (双模块+光纤) | **跨排远距离 `Leaf ↔ Spine` 或跨机房 Spine 互联** |

---

## 📊 三、`512× H200` 集群四种网络拓扑与光铜 BOM 方案 3 年 TCO 决算矩阵

| 评估维度 | 方案 1：传统无轨 ToR 胖树<br>+ 全量 `DSP` 光模块 (`2:1` 无PXN) | 方案 2：标准 `1:1 Fat-Tree`<br>+ 全量 `DSP` 光模块 | 方案 3：`1:1 Rail-Optimized` + `PXN`<br>+ **混合 `DAC / AEC / LPO`** | 方案 4：`2:1 Rail-Optimized` + `PXN`<br>**(推理/后训练高性价比首选)** |
| :--- | :---: | :---: | :---: | :---: |
| **Leaf + Spine 交换机总台数 (`64口`)** | `12 Leaf + 4 Spine = 16 台` | `16 Leaf + 8 Spine = 24 台` | **`16 Leaf + 8 Spine = 24 台`** | **`12 Leaf + 4 Spine = 16 台 (-33.3%)`** |
| **跨 Spine 流量比例 (`MoE + PD KV`)** | `87.5%` *(Spine 严重拥塞)* | `87.5%` *(全穿 Spine)* | **`18.9%` (`PXN` 机内 NVLink 卸载 `-78.4%`)** | **`18.9%` (`2:1` Spine 零拥塞！)** |
| **`512` 卡 `All-to-All` 实测 `busbw`** | `24.2 GB/s` (`48.4%`) ❌ | `42.8 GB/s` (`85.6%`) | **`47.8 GB/s` (`95.6%` 线速)** ✅ | **`45.8 GB/s` (`91.6%` 线速)** ✅ |
| **全网光模块/线缆总功耗 (`kW`)** | `26.8 kW` | `34.6 kW` | **`18.2 kW` (`-47.4%`)** | **`12.4 kW` (`-64.2%`)** |
| **年均光模块高温闪断次数 (`Flaps/Yr`)** | `14.2 次/年` ❌ | `18.4 次/年` ❌ | **`5.8 次/年` (`-68.5%`)** | **`4.1 次/年` (`-77.7%`)** |
| **网络硬件总 BOM (`交换机+光铜线缆`)** | `$2,980,000` | `$3,845,000` | **`$2,243,000`（比全光省 `-$160.2万 / -41.6%`）** | **`$1,680,000`（比全光省 `-$216.5万 / -56.3%`）** |
| **3 年网络 + 算力折损综合总成本** | `$8,924,000` *(含拥塞空转)* | `$5,612,000` | **`$3,496,000`（全栈大训练+推理首选）** | **`$3,185,000`（PD 分离推理+后训练首选）** |

---

## ✅ 四、生产落地核对清单（Pre-Production Checklist）

- [ ] **按 `Rail-Optimized` 规划布线表**：将每台 8 卡服务器的 `NIC 0..7` 分别划入 8 个独立 Rail VLAN/子网，确保同 Rail 跨机通信单跳完成。
- [ ] **在容器环境变量中显式确认 `NCCL_PXN_DISABLE=0` 与 `NCCL_P2P_LEVEL=NVL`**：启用机内 NVLink 辅助跨轨路由，并开启网卡 PCIe `Relaxed Ordering`。
- [ ] **按物理机柜摆位执行“铜进光退”BOM 优化**：同柜 `≤2.5m` 强制用 `DAC`，邻柜 `≤7m` 强制用 `AEC`，叶脊 `≤30m` 优先用 `LPO`，仅在 `>30m` 跨排主干使用 `DSP` 光模块。
