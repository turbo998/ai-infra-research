# 企业级智算高速互联网络实战指南：Scale-Up（`NVLink 4/5 & NVSwitch`）vs. Scale-Out（`InfiniBand NDR/XDR` vs. `RoCEv2 以太网`）、`GPUDirect RDMA` 零拷贝排雷、`PFC+ECN+DCQCN` 缓存水线手算与 `algbw/busbw` 验收准则（`#933`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-ai-network-scaleup-scaleout-rocev2-busbw-933-faq.en.md`)](enterprise-ai-network-scaleup-scaleout-rocev2-busbw-933-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#548`)**: **[打开 Scale-Up vs Scale-Out 阶梯、GPUDirect PIX 排雷、DCQCN 水线与 algbw/busbw 交互 H5 沙盘](../h5/ai-network-scaleup-scaleout-rocev2-busbw-933-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-ai-network-scaleup-scaleout-rocev2-busbw-933-sizer.html](../reports/enterprise-ai-network-scaleup-scaleout-rocev2-busbw-933-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-ai-network-scaleup-scaleout-rocev2-busbw-933-cards.html](../reports/enterprise-ai-network-scaleup-scaleout-rocev2-busbw-933-cards.html)**
> 🔗 **关联教程 (Related H5 Academy)**: [06 智算网络精解](../h5-academy/06-rdma-roce-nvlink.html) · [IB vs. RoCEv2 标杆 FAQ](ib-vs-ethernet-roce-selection-faq.md) · [网络排雷基础 (`#913`)](enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-faq.md)

![Enterprise AI Fabric NVLink vs IB/RoCEv2, GPUDirect RDMA & busbw Sizer Summary](../../assets/svg/enterprise-ai-network-scaleup-scaleout-rocev2-busbw-933-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟看懂智算网络）

在规划百卡至千卡智算集群（训练、后训练或 PD 分离 / MoE 推理）时，架构师必须同时管好两张物理网：**① 机内/机柜内超低延迟互联 `Scale-Up`（`NVLink 4/5 + NVSwitch`）；② 跨节点高速 RDMA 互联 `Scale-Out`（`InfiniBand NDR/XDR` vs. `AI 以太网 RoCEv2`）**。生产中最惨痛的教训莫过于：**花几千万买了 `512× H200` 和 `400G` 网卡，却因为服务器 BIOS 默认没关 `PCIe ACS` 导致流量绕行 CPU 内存跌到 `12.8 GB/s`（损失 `-72.6%`），或者因为交换机 `PFC` 水线配反引发全网暂停风暴死锁！**

1. **一张阶梯表立住 Scale-Up 与 Scale-Out 的物理边界（相差 `18×` 带宽与 `5×` 延迟）**：
   - **Scale-Up（`NVLink 4 = 900 GB/s` 双向，`NVLink 5 = 1,800 GB/s` 双向，延迟 `~0.6 μs`）**：专为每 Token 触发 `120~160` 次的 **`TP`（张量并行 `All-Reduce`）** 与机柜内高频 `EP` 设计；
   - **Scale-Out（单口 `400G IB/RoCEv2 = 50 GB/s` 单向线速，整机 8 卡 `8×400G = 400 GB/s`，延迟 `1.8~3.2 μs`）**：单卡跨机带宽比机内 NVLink 低 **`18 倍`**！因此跨机只允许跑 **训练 `FSDP2 / DP / PP`、MoE 双微批重叠 `DeepEP All-to-All` 以及 PD 分离逐层 `KV Cache RDMA Write`**，严禁跨机裸跑 `TP`！
2. **`GPUDirect RDMA` 零拷贝生命线：必须确认 `nvidia-smi topo -m` 为 `PIX` 且关闭 BIOS `PCIe ACS`**：
   - 正确零拷贝路径：`GPU HBM ➔ 同根 PCIe Switch (PIX) ➔ ConnectX-7 400G RDMA NIC`，全程 **0 CPU 参与、0 主机 DDR5 内存拷贝**，`nccl-tests` 实测 `busbw = 46.8 GB/s`（达 `50 GB/s` 物理线速的 **`93.6%`**）；
   - 一旦虚拟化/安全基线误开 `BIOS PCIe ACS (Access Control Services = Enabled)`，所有 P2P 包被强制送回 CPU Root Complex 经 QPI/UPI 内存桥反弹（退化为 `SYS / PHB`），实测 `busbw` 暴跌至 **`12.8 GB/s`（损失 `-72.6%`，相当于白白浪费 `48× H200 = $3.46M` 算力）**！
3. **`RoCEv2` 无损流控“不死锁”黄金不等式与两层 `Rail-Optimized + NCCL PXN` 降本 `-46.9%`**：
   - 交换机端口缓存必须严格遵守四级水位不等式：
     $$\text{ECN } K_{\min}\ (\mathbf{150\text{ KB}}) \ll \text{ECN } K_{\max}\ (\mathbf{600\text{ KB}}) \ll \text{PFC } X_{\text{off}}\ (\mathbf{1,250\text{ KB}}) < \text{Port Headroom}$$
     让 `DCQCN` 先通过 `ECN` 标记温柔降速，`99.9%` 拥塞在触发 `PFC Pause` 硬刹车前即被化解，并强制开启交换机硬件 **`200 ms PFC Watchdog`** 兜底防死锁；
   - 对于 `≤ 512~1,024 GPU` 集群，采用 **两层高基数 `8-Rail 轨优化叶脊拓扑 + NCCL PXN`（机内 `900 GB/s NVSwitch` 借道跨轨转发）**，使 **`88.5%` 跨机流量在第 1 层 Leaf 交换机 1 跳闭环**，直接砍掉第 3 层 Core 交换机与半数长距光模块，网络 BOM 从 `$3.20M` 压至 **`$1.70M`（净省 `$1.50M / -46.9%`）**！

| 核心网络指标（`512× H200` 智算集群，`8×400G/节点`） | ⛔ 踩坑配置：默认 `ACS=On` + 静态 ECMP + 错误 PFC 水线 | 💎 顶配三层 `InfiniBand NDR` 胖树（Fat-Tree） | ✅ 推荐配置：两层 `8-Rail RoCEv2 + PIX + DCQCN + NCCL PXN` | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **`GPUDirect RDMA` 拓扑路径** | `SYS / PHB`（绕行 CPU DDR5 内存反弹） | `PIX`（PCIe Switch 零拷贝直通） | **`PIX`（`ACS=Disabled` + `nvidia-peermem` 零拷贝直通）** | **消除 CPU 内存瓶颈** |
| **跨机 `All-Reduce` 实测 `busbw`** | **`12.8 GB/s`（仅达 `400G` 线速 `25.6%`！）** | `47.5 GB/s`（`95.0%` 线速，SHARP 可更高） | **`46.8 GB/s`（达 `50 GB/s` 物理线速的 `93.6%`，`3.66×` 提速）** | **追平 IB `98.5%` 性能** |
| **PFC 暂停风暴与死锁事故率** | 高发（`XOFF` 早于 `ECN` 引发级联反压） | `0.0%`（原生链路层 Credit 流控） | **`0.0%`（$K_{\min} \ll K_{\max} \ll X_{\text{off}}$ + `200ms Watchdog`）** | **100% 无损且零死锁** |
| **交换机与光模块网络 BOM** | `$2.80M` | `$3.20M`（三层 IB 交换机 + 全光模块） | **`$1.70M`（两层 64 口 Leaf/Spine + 机柜内 `DAC/AEC` 铜缆）** | **网络硬件直省 `$1.50M (-46.9%)`** |
| **3 年网络 + 算力挽回综合收益** | 慢通信拖累损失 `48× H200` (`-$3.46M`) | 基准 `$0` | **净省 `$1.50M` 网络 BOM + 解救 `48× H200 ($3.46M)` = `+$4.96M`** | **512 卡集群最佳 TCO 解** |

---

## 💬 二、架构师灵魂拷问与步步手算（Soul-Searching Q&A & Step-by-Step Math）

### Q1：Scale-Up（`NVLink`）和 Scale-Out（`IB / RoCEv2`）在带宽、延迟、协议栈和适用并行维度上到底差多少？

| 对比维度 | **Scale-Up：机内 `NVLink 4/5` & 机柜 `NVL72`** | **Scale-Out：`InfiniBand NDR/XDR`** | **Scale-Out：`AI 以太网 RoCEv2 (Spectrum-X / UEC)`** | **传统云主机网络：`TCP/IP (veth/Overlay)`** |
| :--- | :--- | :--- | :--- | :--- |
| **单卡双向带宽** | **`900 GB/s` (H200 NVLink 4)** / **`1,800 GB/s` (B200 NVLink 5)** | `400 Gbps = 50 GB/s` 单向（NDR）/ `100 GB/s`（XDR） | `400 Gbps = 50 GB/s` 单向 / `800 Gbps = 100 GB/s` | `25~100 Gbps`（`3~12 GB/s`） |
| **端到端通信延迟** | **`~0.6 μs`**（SM 寄存器 `LD/ST` 显存直访） | **`~1.5 ~ 1.8 μs`**（原生 IB 交换芯片） | **`~2.2 ~ 3.2 μs`**（RoCEv2 UDP/IP 封装） | `25 ~ 80 μs`（内核协议栈中断拷贝） |
| **最大域规模** | 单机 **`8` 卡**（HGX）/ 机柜铜背板 **`72` 卡**（GB200 NVL72） | 单集群 **`1,024 ~ 65,536+` 卡** | 单集群 **`128 ~ 32,768+` 卡** | 任意规模（但无法跑 RDMA） |
| **承载的核心负载** | **`TP`（张量并行 All-Reduce）**、机柜内高密 `EP` | 超千卡预训练 `FSDP/DP`、跨机 `DeepEP`、SHARP 网内归约 | **`≤1,024` 卡训推一体、`PD 分离 KV 传输`、跨机 `DP×EP`** | 仅限北向 HTTP/SSE API 流量与独立 `DP` 副本 |

### Q2：交换机上的 `ECN` 和 `PFC` 水线到底该怎么手算？为什么配错顺序就会引发全集群死锁？

1. **RDMA 为什么需要“无损网络（Lossless Network）”？**
   - 传统网卡一旦丢 1 个包，早期的 RDMA `Go-Back-N` 重传机制会把该包之后已经发在路上的所有包全部作废重发，有效带宽瞬间跌去 `80%`！
2. **三道防线的物理分工与水线手算公式**：
   - **第一道防线：`ECN + DCQCN`（提前温柔踩刹车，在队列还很浅时通知源端网卡降速）**：
     - 当交换机出端口队列长度超过 $K_{\min}$ 时，交换机开始以线性概率把数据包 IP 头的 `ECN` 位标为 `11 (CE)`；接收端网卡收到后立刻向发送端网卡发回 `CNP（拥塞通知包）`，发送端网卡硬件立即下调该 QP 的发送速率；
     - **公式**：$K_{\min} \ge \text{BDP} = \text{RTT} \times \text{LineRate}$。对于 `400 Gbps (50 GB/s)`、机房内 `RTT = 3.0 μs`：
       $$K_{\min} = 3.0\ \mu\text{s} \times 50\text{ MB/ms} = \mathbf{150\text{ KB}}, \quad K_{\max} = 4 \times K_{\min} = \mathbf{600\text{ KB}}$$
   - **第二道防线：`PFC (Priority Flow Control 802.1Qbb)`（最后关头拉手刹，防硬件丢包）**：
     - 只有当突发 Incast 极其剧烈、`ECN` 来不及降速、队列一路涨到 $X_{\text{off}}$（如 **`1,250 KB`**）时，交换机才向上游发送 `PFC Pause` 帧暂停该优先级（`Priority 3`）发包；
     - 上游收到 `Pause` 帧并停火需要走完一根光纤的往返时间 $\text{RTT}_{\text{link}}$ + 网卡 MAC 响应时间（约 `1.2 ~ 2.0 μs`），这段时间仍在涌入的“在途飞行字节”必须由交换机预留的 **Headroom 缓冲池** 兜住：
       $$B_{\text{headroom}} \ge 2 \times T_{\text{propagation+MAC}} \times \text{LineRate} + 2 \times \text{MTU} \approx \mathbf{200\sim 320\text{ KB}}$$
   - **第三道防线：`PFC Watchdog`（`200 ms` 强制断路器）**：
     - 若某块故障网卡一直发 `Pause` 帧超过 **`200 ms`**，交换机硬件看门狗强制将该端口切换为软件丢包模式，防止 `Pause` 帧像多米诺骨牌一样传遍 Leaf ➔ Spine 锁死整张网！

### Q3：验收集群时跑 `nccl-tests`，报告里的 `algbw`（算法带宽）和 `busbw`（总线带宽）怎么换算？多少分才算合格？

1. **为什么要把 `algbw` 换算成 `busbw` 才能跟网卡物理线速对比？**
   - 假设 `n = 64` 张卡做 `All-Reduce`，数据张量大小为 $S$ 字节，耗时为 $t$ 秒。
   - **算法带宽（Algorithm Bandwidth）** 只看逻辑结果：$\text{algbw} = \frac{S}{t}$；
   - 但物理上，Ring All-Reduce 需要先做 1 轮 `Reduce-Scatter`（每卡发 $\frac{n-1}{n}S$），再做 1 轮 `All-Gather`（每卡又发 $\frac{n-1}{n}S$），**每张卡物理网卡实际发送的总字节数是 $2 \times \frac{n-1}{n} \times S$**！
   - 因此，真正反映物理网卡压榨率的 **总线带宽（Bus Bandwidth）** 公式为：
     $$\text{busbw}_{\text{All-Reduce}} = \text{algbw} \times \frac{2(n - 1)}{n}, \quad \text{busbw}_{\text{All-to-All}} = \text{algbw} \times \frac{n - 1}{n}$$
2. **Day-0 交付验收硬门禁（以单卡单口 `400 Gbps = 50.0 GB/s` 物理线速为例）**：
   - 当 $n = 64$、消息大小 `1 GB ~ 4 GB` 时，换算系数 $\frac{2(64-1)}{64} = \mathbf{1.96875}$；
   - 若实测 `algbw = 23.77 GB/s`，则物理总线带宽 $\text{busbw} = 23.77 \times 1.96875 = \mathbf{46.80\text{ GB/s}}$（达 `50 GB/s` 物理线速的 **`93.6%`**，**优秀通过 ✅**！）；
   - **红线标准**：跨机同轨/全集群 `All-Reduce busbw` 必须 **`≥ 45.0 GB/s`（`≥ 90%` 线速）**；若低于 `35 GB/s`，立即排查：① `nvidia-smi topo -m` 是否退化为 `SYS`（`ACS` 未关）；② 是否未加载 `nvidia-peermem`；③ 是否有劣化光模块触发 FEC 重传或 PFC 暂停。

---

## 🏗️ 三、GPUDirect RDMA 零拷贝路径与两层 8-Rail + NCCL PXN 拓扑图（Reference Architecture）

```mermaid
flowchart TB
    subgraph Node["8×H200 智算节点内部 (1:1 PCIe Gen5 Switch 零拷贝拓扑)"]
        direction LR
        GPU0["GPU 0..3 HBM3e"] <==>|"机内 Scale-Up: 900 GB/s NVSwitch (0.6μs)"| GPU4["GPU 4..7 HBM3e"]
        GPU0 ==>|"GPUDirect RDMA (PIX 零拷贝: BIOS ACS=Off)"| SW0["PCIe Gen5 Switch"]
        SW0 ==>|"绕过 CPU 与主机 DDR5!"| NIC0["400G RoCEv2 / IB NIC #0..3"]
    end

    subgraph Fabric["两层 8-Rail 轨优化叶脊网络 (88.5% 流量在 Leaf 1 跳闭环 · 省去第 3 层 Core)"]
        NIC0 ==>|"Rail #0..3 专属上行 (DAC/AEC/LPO)"| LEAF["Rail Leaf 交换机<br/>ECN K_min=150KB << K_max=600KB << PFC XOFF=1,250KB<br/>+ 200ms 硬件 PFC Watchdog"]
        LEAF <==>|"仅 11.5% 跨 Pod 流量上行 (Adaptive Routing / DLB)"| SPINE["Spine 交换机层 (1:1 无超订)"]
    end
```

---

## ✅ 四、生产落地核对清单（Pre-Production Checklist）

- [ ] **装机第一件事：进 BIOS 强制将 `PCIe ACS (Access Control Services)` 设为 `Disabled`**，加载 `nvidia-peermem` 内核模块，并运行 `nvidia-smi topo -m` 确认每张 GPU 与对应网卡关系均为 **`PIX`**（严禁出现 `SYS` 或 `PHB`）；
- [ ] **核对交换机无损队列水线顺序**：确保 `ECN K_min (150 KB) << ECN K_max (600 KB) << PFC XOFF (1,250 KB)`，并开启 **`200 ms` 硬件 PFC Watchdog** 与动态路由（`AR / Flowlet DLB / Packet Spraying`）；
- [ ] **在 `≤ 512~1,024` 卡规模优先采用两层 `8-Rail 轨优化 + NCCL PXN` 拓扑**，机柜内 `≤ 3m` 100% 采用 `0W DAC` 无源铜缆、相邻柜 `3~7m` 采用 `AEC` 有源铜缆，将网络 BOM 与光模块闪断率同步砍半；
- [ ] **执行 Day-0 `nccl-tests` 三级门禁**：① 单机 8 卡 NVLink `busbw ≥ 360 GB/s`；② 双机同轨 P2P RDMA `busbw ≥ 46.5 GB/s`；③ 全集群 `512` 卡 `All-Reduce busbw ≥ 45.0 GB/s (≥90% 线速)`。
