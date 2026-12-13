# 企业级智算高速互联网络全景指南：Scale-Up（`NVLink 4/5 & NVSwitch`）vs. Scale-Out（`InfiniBand NDR/XDR` vs. `RoCEv2 AI 以太网`）、`GPUDirect RDMA` 零拷贝、`PFC+ECN+DCQCN` 水线手算与 `algbw/busbw` 换算（`#913`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-faq.en.md`)](enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#528`)**: **[打开 NVLink vs. IB/RoCEv2、GPUDirect 零拷贝、ECN/PFC 水线与 busbw 换算交互沙盘 H5](../h5/nvlink-ib-rocev2-gpudirect-dcqcn-913-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-sizer.html](../reports/enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-cards.html](../reports/enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [IB vs. RoCEv2 基础 FAQ (`ib-vs-ethernet-roce-selection-faq.md`)](ib-vs-ethernet-roce-selection-faq.md) · [两层轨优化与 PXN 光铜 BOM (`#847`)](enterprise-rdma-rail-optimized-vs-fattree-pxn-optical-bom-sizer-faq.md) · [6 册 H5 精学馆第 6 册](../h5-academy/06-rdma-roce-nvlink.html)

![Enterprise AI High-Speed Network NVLink vs IB/RoCEv2 Summary](../../assets/svg/enterprise-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-913-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟读懂智算网络三大核心定律）

智算网络与传统云计算数据中心网络有着本质区别：传统云网络是“成千上万条低带宽、高熵短连接 TCP 流”，而大模型训练与推理（PD 分离 KV 传输、MoE `All-to-All`、训练 `All-Reduce`）是 **“极少数几条 `400Gbps` 满速并发、微秒级同步等待、零丢包容忍的 RDMA 大象流（Elephant Flows）”**。架构师只需掌握以下三大核心结论：

1. **Scale-Up（`NVLink / NVSwitch`）与 Scale-Out（`InfiniBand / RoCEv2`）差 `18 倍` 带宽与 `6 倍` 延迟**：
   - **Scale-Up（机内 8 卡 `HGX` / 机柜 72 卡 `GB200 NVL72`）**：`NVLink 4` 提供 **`900 GB/s`** 双向总带宽（`NVLink 5` 达 **`1,800 GB/s`**），延迟仅 **`~1.5 μs`**。必须将高频通信的 **`TP`（张量并行，每词 160 次同步）** 锁死在 Scale-Up 域内；
   - **Scale-Out（跨机 `400G NDR IB / RoCEv2` = 单向线速 `50 GB/s`，`800G XDR = 100 GB/s`）**：带宽比 NVLink 窄 **`18×`**，专门承载 **PD 分离跨机 KV 传输、MoE 跨机 `DeepEP All-to-All` 与分布式训练 `FSDP2 / DP / PP`**。
2. **为什么新交付的 `400G` 集群跑 `nccl-tests` 只有 `12.8 GB/s`？—— 排查 `GPUDirect RDMA` 与 `BIOS PCIe ACS` 头号地雷**：
   - **真 `GPUDirect RDMA`（GDR 零拷贝）**：在同一个 PCIe Switch 下，网卡（ConnectX-7/8）通过 `nvidia-peermem` 直接通过 PCIe P2P 读写 GPU HBM 显存，**完全绕过 CPU 与主机 DDR5 内存**，实测 `All-Reduce busbw` 达 **`46.8 GB/s`（线速的 `93.6%`）**；
   - **头号踩坑（`BIOS PCIe ACS = Enabled`）**：服务器出厂默认开启虚拟化隔离 `ACS`，强行把 GPU 到同槽位网卡的 P2P 流量劫持上送到 CPU Root Complex 和系统内存做中转（Bounce Buffer），导致带宽瞬间暴跌 **`-72.6%`（从 `46.8 GB/s` 跌至 `12.8 GB/s`，慢 `3.66×`）**！
3. **`InfiniBand` vs. `RoCEv2` 选型边界、交换机 `ECN << PFC` 缓存水线铁律与 `512` 卡集群 TCO（净省 `$4.96M`）**：
   - **`>= 1,024 GPU` 超大同步预训练**：优先 **`InfiniBand NDR/XDR`**（链路层原生 Credit 流控天然无死锁 + `SHARP` 交换机网内硬件规约）；
   - **`<= 512–1,024 GPU` 企业推理（PD 分离 / MoE）、后训练与 K8s 共池**：优先 **`AI 以太网 RoCEv2`（采用 `两层 Rail-Optimized 轨优化叶脊拓扑 + NCCL PXN + 动态喷洒 DLB`）**，省去第三层 Spine 交换机与半数长距光模块，将 `512` 卡网络 BOM 从 `$3.20M` 压至 **`$1.70M`（净省 `$1.50M / -46.9%`）**，同时消除通信阻塞解救 **`48× H200`（价值 `$3.46M`）**，3 年综合创效 **`$4.96M`**！

| 核心网络评估指标（`512× H200` 集群 · `400G` 互连） | ⛔ 未调优 RoCEv2（`BIOS ACS 未关` + `静态五元组 ECMP` + `纯 PFC`） | 💎 三层胖树 `InfiniBand NDR`（`3-Tier Fat-Tree`） | ✅ **两层轨优化 `RoCEv2 + NCCL PXN + GPUDirect + DCQCN/DLB`** | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **单卡 `400G` 实测集合通信总线带宽 `busbw`** | `12.8 GB/s`（绕行 CPU 内存 + 哈希碰撞） | **`47.4 GB/s`**（`94.8%` 线速） | **`46.8 GB/s`（`93.6%` 线速，关闭 ACS 提速 `3.66×`）** | **追平 IB `98.7%` 性能** |
| **流控与防死锁机制（`ECN` vs. `PFC`）** | 频繁触发 PFC 暂停风暴与级联死锁 | 硬件 Credit 原生无损 | **`ECN K_min(150KB) << K_max(600KB) << PFC XOFF(1,250KB)` + `200ms 看门狗`** | **`99.9%` 拥塞由 ECN 平滑化解，零死锁** |
| **跨节点 1 跳 Leaf 闭环流量占比** | `12.5%`（`87.5%` 流量跨 Spine 冲突） | 全通三层 Fat-Tree | **`88.5%`（借道机内 `900 GB/s NVSwitch` 执行 `NCCL PXN`）** | **消除第三层 Core 交换机** |
| **512 卡网络硬件 BOM 与 3 年综合收益** | 阻塞浪费 `48× H200`（损失 `$3.46M` 算力） | 网络 BOM **`$3.20M`** | **网络 BOM `$1.70M`（省 `$1.50M`）+ 解救 `48` 卡（`$3.46M`）** | **3 年综合净省 `$4.96M`** |

---

## ❓ 二、架构师灵魂拷问（Q&A · 手算 ECN/PFC 水线与 `algbw/busbw`）

### Q1：为什么 RoCEv2 网络会出现“PFC 暂停风暴”甚至整网死锁？交换机 Buffer 的 `ECN` 和 `PFC` 水线到底该怎么配？
- **事故机理**：`PFC (Priority Flow Control)` 是二层链路级“急刹车”——当下游交换机端口入队缓存快满（达到 `XOFF` 阈值）时，向上游发 PAUSE 帧强行停发该优先级队列。如果管理员**没开 ECN 或把 ECN 阈值设得比 PFC 还高**，所有拥塞全靠 PFC 急刹车，就会像高速公路连环追尾一样，PAUSE 帧一级级反压锁死整个交换平面！
- **黄金水线手算定律（`ECN 必须比 PFC 早触发 8 倍以上`）**：
  1. **`ECN` 早鸟降速区（`K_min = 150 KB`, `K_max = 600 KB`, `P_max = 10%`）**：队列刚积压 `150 KB`（约 `37` 个 4KB RoCE 帧，仅增加 `3 μs` 排队延迟）时，交换机立即在 IP 头打上 `CE` 拥塞标记，通知端侧网卡 `DCQCN` 硬件引擎平滑下调发送速率，**把 `99.9%` 的拥塞消灭在萌芽状态**；
  2. **`PFC` 兜底急刹车区（`XOFF = 1,250 KB`, `XON = 950 KB`）**：只有当极端微突发冲破 ECN 防线达到 `1,250 KB` 时才触发 PFC 暂停，且端口顶部必须预留足够的 **吸收飞行中报文 Headroom**：
     $$\text{Buffer}_{\text{Headroom}} \ge 2 \times \text{BW}_{\text{port}} \times \left(\text{RTT}_{\text{cable}} + T_{\text{switch\_pipe}} + T_{\text{nic\_pause}}\right) \approx \mathbf{180\text{ KB}}\ (\text{@ 400GbE})$$
  3. **保命底线（`PFC Watchdog = 200 ms`）**：交换机强制开启硬件 PFC 看门狗，一旦某端口被坏网卡持续 PAUSE 超过 `200 ms`，自动切换为丢包模式释放上游队列，**绝对防止单卡故障拖死整网**！

### Q2：跑 `nccl-tests` 验收集群时，输出的 `algbw`（算法带宽）和 `busbw`（总线带宽）差在哪？为什么必须看 `busbw`？
- **公式推导**：
  - **算法带宽 `algbw`** 只管“张量大小 $S$ 除以耗时 $t$”：$\text{algbw} = S / t$；
  - 但不同集合通信原语在物理链路上搬运的数据量倍数完全不同！在 $N$ 张卡的 `Ring All-Reduce` 中，每个数据块要走完 `Reduce-Scatter`（$N-1$ 步）和 `All-Gather`（$N-1$ 步），实际在网卡总线上流过的字节数是 $2 \times \frac{N-1}{N} \times S$。因此 **真实硬件总线带宽 `busbw`** 为：
    $$\text{busbw}_{\text{AllReduce}} = \text{algbw} \times \frac{2(N - 1)}{N}, \quad \text{busbw}_{\text{AllToAll / Broadcast}} = \text{algbw} \times \frac{N - 1}{N}$$
- **算例**：在 `64` 卡 `400GbE`（单向物理线速 `50.0 GB/s`）集群跑 `all_reduce_perf`，若测出 `algbw = 23.8 GB/s`，则真实网卡总线带宽为：
  $$\text{busbw} = 23.8 \times \frac{2 \times 63}{64} = 23.8 \times 1.96875 = \mathbf{46.86\text{ GB/s}} \ (\text{达到 400G 物理线速的 } \mathbf{93.7\%}\text{，验收合格！})$$

---

## 🏗️ 三、Scale-Up + Scale-Out 轨优化双平面与 GPUDirect 零拷贝架构图

```mermaid
flowchart TB
    subgraph Node["8× H200 / B200 计算节点 (Scale-Up 机内超高速域)"]
        NVSW["NVSwitch 全互连背板 (900–1,800 GB/s 双向 · ~1.5 μs)<br/>承载 TP<=8 张量并行 + NCCL PXN 跨轨借道转发"]
        GPU0["GPU 0 (HBM3e)"] <--> NVSW
        GPU7["GPU 7 (HBM3e)"] <--> NVSW
        PCIE0["PCIe Gen5 Switch #0<br/>(BIOS ACS = Disabled · 零 CPU 绕行!)"]
        PCIE7["PCIe Gen5 Switch #3<br/>(BIOS ACS = Disabled · 零 CPU 绕行!)"]
        GPU0 <-->|"GPUDirect RDMA P2P (46.8 GB/s)"| PCIE0
        GPU7 <-->|"GPUDirect RDMA P2P (46.8 GB/s)"| PCIE7
        NIC0["400G RDMA NIC #0 (Rail 0)"]
        NIC7["400G RDMA NIC #7 (Rail 7)"]
        PCIE0 <--> NIC0
        PCIE7 <--> NIC7
    end

    subgraph Fabric["两层 Rail-Optimized 轨优化无损 RDMA 网络 (Scale-Out 跨机域)"]
        LEAF0["Rail 0 ToR / Leaf 交换机<br/>(汇聚全集群所有节点的 NIC #0 · 88.5% 流量 1 跳闭环!)<br/>ECN K_min=150KB << K_max=600KB << PFC XOFF=1250KB + 200ms Watchdog"]
        LEAF7["Rail 7 ToR / Leaf 交换机<br/>(汇聚全集群所有节点的 NIC #7)"]
        SPINE["高基数 Spine 交换机层 (DLB 动态流片 / 逐包喷洒 Packet Spraying)"]
        NIC0 <-->|"DAC / AEC / LPO"| LEAF0
        NIC7 <-->|"DAC / AEC / LPO"| LEAF7
        LEAF0 <--> SPINE
        LEAF7 <--> SPINE
    end
```

---

## ✅ 四、生产落地核对清单（SA Pre-Production Checklist）

- [ ] **Day-0 必查 `BIOS PCIe ACS = Disabled` 与 `nvidia-peermem` 模块加载**：确保 `nccl-tests` 单轨 `400G` `All-Reduce busbw >= 45.0 GB/s`；
- [ ] **严格按 `ECN K_min (150 KB) << K_max (600 KB) << PFC XOFF (1,250 KB)` 配置交换机队列**，并启用 `200 ms` 硬件 PFC Watchdog；
- [ ] **启用 `Rail-Optimized` 同号网卡汇聚拓扑并验证 `NCCL_PXN_DISABLE=0`**，让跨轨通信优先借道机内 `900 GB/s` NVSwitch，消减 `88.5%` 跨层流量；
- [ ] **MoE `All-to-All` 与 PD 分离集群强制开启交换机动态负载均衡（`DLB` / `Adaptive Routing` / `Packet Spraying`）**，根治静态五元组 ECMP 哈希碰撞。
