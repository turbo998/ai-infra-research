# 企业级智算无损网络（RoCEv2 vs. InfiniBand NDR/XDR vs. UEC）拥塞控制调优与 `algbw / busbw` 手算指南：`PFC + ECN + DCQCN` 水位线公式、自适应包喷洒路由与 512 卡集群 TCO

> **Language / 语言**: **简体中文** | [English](./enterprise-rocev2-ib-uec-pfc-ecn-dcqcn-algbw-busbw-network-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/rocev2-ib-uec-pfc-ecn-dcqcn-algbw-busbw-network-lab.html) · [🧮 HTML 交互容量计算器](../reports/enterprise-rocev2-ib-uec-pfc-ecn-dcqcn-algbw-busbw-network-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-rocev2-ib-uec-pfc-ecn-dcqcn-algbw-busbw-network-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_rocev2_ib_uec_pfc_ecn_dcqcn_algbw_busbw_network_sizer/README.md)

![企业级智算无损网络 RoCEv2 vs InfiniBand vs UEC 拥塞控制与 algbw/busbw 手算总结图](../../assets/svg/enterprise-rocev2-ib-uec-pfc-ecn-dcqcn-algbw-busbw-network-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速读）

| 评估维度 | 方案 A：未调优传统以太网 `RoCEv2`（静态五元组 `ECMP` 哈希 + 默认 `PFC` 阈值，无包喷洒） | 方案 B：专有 `NVIDIA Quantum-2 400G InfiniBand NDR`（基于硬件 Credit 无损流控 + SHArP/AR） | 方案 C（高性价比企业标准）：**调优 8-Rail `400G/800G RoCEv2`（`Spectrum-X / Broadcom Tomahawk-5` 动态包喷洒 + `ECN 先于 PFC` 黄金水位 + 网卡乱序重排）** |
| :--- | :--- | :--- | :--- |
| **适用业务场景** | 传统通用云存储网络直接拿来跑大模型（极易翻车！） | 万卡级超大规模基座预训练实验室（不计网络溢价与单一供应商锁定） | **百卡至数千卡企业推理与后训练集群（如 `512× H200` = `64` 台 8 卡节点跑 `671B MoE Wide-EP`、PD 分离 KV 传输与 `verl GRPO`）** |
| **512 卡 `All-to-All` 总线带宽 (`busbw`)** | **`27.0 GB/s/卡`（总线效率仅 `54.0%`！）**（静态 ECMP 将两条 `400G` 大象流哈希撞在同一条 Spine 上行口） | `47.1 GB/s/卡`（总线效率 `94.2%`） | **`46.4 GB/s/卡`（总线效率高达 `92.8%`，提速 `1.72×`！与专有 IB NDR 差距缩小至 `<1.5%`）** |
| **PFC 暂停风暴与死锁发生率** | **`34.2%` 批次遭遇 PFC 级联反压停顿**（甚至引发跨交换机环路死锁） | `0.0%`（链路层 Credit 机制无 PFC 帧） | **`0.0%` 死锁（`ECN K_min=150KB` 提前触发 `DCQCN` 源端平滑降速，99.8% 拥塞在触碰 `PFC X_off` 前化解 + `200ms` PFC 看门狗兜底）** |
| **因网络等待浪费的昂贵 GPU 算力** | **白白浪费 `21.8%` 的集群算力（等效 `112× H200 = $882.0万` 算力在空等网卡！）** | 浪费 `<1.5%` | **浪费 `<2.2%`（相比未调优 RoCEv2 直接救回价值 `$882.0万` 的 `112× H200` 等效算力！）** |
| **512 卡网络交换机+光模块 BOM 成本** | `$345.0万`（硬件虽省，但浪费了 `$882万` 的 GPU 时间，得不偿失） | **`$646.0万`**（专有 IB 交换机、光模块与维保溢价高） | **`$378.0万`（网络 BOM 比 InfiniBand 净省 `$268.0万 / -41.5%`，且 100% 兼容标准以太网生态與 SONiC 运维！）** |

> **架构师一句话定乾坤**：在智算网络选型中，企业架构师最怕两个极端——要么听信“以太网跑不了大模型”而多花 **`+70%` 溢价（多掏 `$268万`）买全套专有 InfiniBand**；要么买了廉价标准以太网交换机却 **直接用默认静态 `ECMP` 和默认 `PFC` 水位上线，结果 `400G` 网卡只跑出 `27 GB/s`（`54%` 效率），导致价值 `$4,032万` 的 `512× H200` 有 `21.8%` 的时间（相当于 `112` 张 H200，价值 `$882万`！）在傻等网络同步**！
> 事实上，`RoCEv2` 之所以在未调优时表现糟糕，是因为大模型 RDMA 通信是典型的 **“少数几条单流高达 `400Gbps` 的极粗大象流（Elephant Flows）+ 毫秒级同步突发 Incast”**：传统静态五元组 `ECMP` 极易把两股 `400G` 洪流哈希到同一根 `400G` 上行链路上（瞬间 `200%` 过载触发 `PFC` 死锁，而旁边另一根 `400G` 链路却 `0%` 空载！）。只要实施 **三项现代无损智算以太网改造**：① **拓扑与路由层**：采用 **8-Rail 轨道优化拓扑 + 逐包自适应喷洒路由（Adaptive Packet Spraying，如 `Spectrum-X / Broadcom DLB / UEC`）+ 网卡硬件乱序直接落盘（Out-of-Order RDMA Placement）**，把 `54%` 的哈希冲突瓶颈彻底打碎；② **流控水位层**：严格执行 **“ECN 早标、PFC 晚保底（ECN-First, PFC-Last）”** 黄金公式（设 `ECN K_min = 150 KB` 远低于 `PFC X_off = 480 KB`），让网卡 `DCQCN` 在队列刚抬头时就微调发送速率；③ **安全阀**：开启交换机 **`200ms PFC Watchdog`** 防坏卡死锁，即可在以太网上跑出 **`92.8%` 的总线带宽效率（`46.4 GB/s`）**，比 InfiniBand 净省 **`$268.0万`（`-41.5%` 网络 BOM）**！

---

## 2. 架构师必考：`algbw` 与 `busbw` 精确换算及 `PFC + ECN + DCQCN` 水位手算公式

```mermaid
flowchart TB
    subgraph Problem["❌ 为什么传统静态 ECMP + 默认 PFC 会把 400G 网卡废掉一半？"]
        E1["GPU A1 (400G RDMA 流 #1)<br/>五元组 Hash = 0x01"] & E2["GPU B1 (400G RDMA 流 #2)<br/>五元组 Hash = 0x01 (哈希碰撞!)"] -->|"800G 洪流挤进同一根 400G Spine 口<br/>旁路 Link #2 却 0% 空闲!"| L1["Leaf 交换机队列瞬间冲破 PFC X_off<br/>向上游狂发 Pause 暂停帧 ➔ 级联反压死锁<br/>实测有效 busbw 跌至 27.0 GB/s (54%)"]
    end

    subgraph Solution["✅ 调优 8-Rail 无损以太网：自适应包喷洒 + ECN-First 黄金水位 (busbw = 92.8%)"]
        direction LR
        S1["1. 网卡 + 交换机包喷洒 (Packet Spraying)<br/>• 交换机按端口实时队列深度逐包负载均衡<br/>• 网卡 (CX-7/BF-3) 开启硬件乱序重排 (OOO Direct Placement)<br/>• 8 根上行口负载均衡度 >98%"]
        S2["2. ECN-First, PFC-Last 三道缓冲水位线<br/>• 队列达 K_min=150KB: 立即打 ECN 标记通知源网卡 DCQCN 降速<br/>• 队列达 K_max=1,200KB: 10% 概率强标 ECN<br/>• 仅当瞬时微突发冲到 PFC X_off=480KB (独立 Headroom) 才触发无损暂停"]
        S3["3. 200ms PFC Watchdog 硬件熔断<br/>• 若某故障网卡持续发 Pause >200ms<br/>• 交换机自动切为丢包模式隔离故障口，绝不传染全网!"]
        S1 --> S2 --> S3
    end
```

### 2.1 `algbw`（算法带宽）与 `busbw`（硬件总线带宽）手算换算公式
在运行 `nccl-tests`（`all_reduce_perf` 或 `alltoall_perf`）验收智算网络时，架构师必须分清两个核心指标：
1. **算法带宽（Algorithm Bandwidth, $\text{algbw}$）**：张量字节大小 $S_{\text{bytes}}$ 除以集合通信耗时 $t$：
   $$\text{algbw} = \frac{S_{\text{bytes}}}{t}$$
2. **总线带宽（Bus Bandwidth, $\text{busbw}$）——反映物理网卡/NVLink 真实硬件利用率的唯一金标准**：
   - **对于 `AllReduce`（Dense 模型 TP/DP 同步，采用 Ring/Tree 算法，每卡需收发 $2\frac{N-1}{N} S_{\text{bytes}}$ 数据）**：
     $$\text{busbw}_{\text{AllReduce}} = \text{algbw} \times \frac{2(N - 1)}{N}$$
   - **对于 `All-to-All`（稀疏 MoE 专家并行 `EP` 分发与聚合，每卡向其余 $N-1$ 卡发送 $\frac{N-1}{N} S_{\text{bytes}}$ 数据）**：
     $$\text{busbw}_{\text{All-to-All}} = \text{algbw} \times \frac{N - 1}{N}$$
   - **验收红线公式**：单张 `400 Gbps` 网卡的理论物理单向线速为 **`50.0 GB/s`**。在 `512` 卡跨机 `All-to-All` 测试中，调优达标的 `RoCEv2 / InfiniBand` 集群必须跑出 **`busbw ≥ 45.0 GB/s`（即线速效率 `≥ 90%`）**；凡低于 `35 GB/s`，100% 存在 ECMP 哈希极化、PFC 反压风暴或 PCIe ACS 未关闭问题！

### 2.2 `PFC + ECN + DCQCN` 交换机缓冲水位线手算公式（以 `400Gbps`、`RTT = 12 μs` 为例）
1. **第一道防线：`ECN` 显式拥塞通知门限（$K_{\min}, K_{\max}, P_{\max}$）**：
   - $K_{\min}$ 必须大于单链路带宽时延积（$\text{BDP} = 400\text{ Gbps} \times 12\ \mu\text{s} = 600\text{ Kbits} = 75\text{ KB}$）的 `2 倍`，防止正常全速流水被误判为拥塞而降速：
     $$K_{\min} = 2 \times \text{BDP} = \mathbf{150\text{ KB}}, \quad K_{\max} = \mathbf{1,200\text{ KB}}, \quad P_{\max} = \mathbf{10\%}$$
2. **第二道保底防线：`PFC` 无损暂停帧动态阈值与死区预留（Headroom $X_{\text{hdrm}}$）**：
   - 当下游交换机发出 `PFC Pause` 帧到上游网卡真正停止发包的飞行时间内（ケーブル传输延迟 + MAC 解析延迟 $t_{\text{react}} \approx 1.8\ \mu\text{s}$），链路上仍在飞行的在途字节必须被安全接住而绝不丢包：
     $$X_{\text{hdrm}} \ge 2 \times B_{\text{port}} \times t_{\text{react}} + 2 \times \text{MTU} = 2 \times 50\text{ GB/s} \times 1.8\ \mu\text{s} + 9\text{ KB} \approx \mathbf{189\text{ KB}} \quad (\text{工程实配 }\mathbf{256\text{ KB}})$$
   - `PFC X_off` 触发水位设为 **`480 KB/端口`**（确保 `ECN K_min = 150 KB` 早已提前启动 DCQCN 降速，仅极端微突发才触碰 `PFC`）！

---

## 3. 三大智算 Scale-Out 网络技术路线横向选型决策矩阵

| 评估维度 | 传统未调优 `400G RoCEv2` (静态 ECMP) | 专有 `400G/800G InfiniBand (NDR/XDR)` | 现代调优 `400G/800G RoCEv2` (`Spectrum-X / Tomahawk-5 / UEC`) |
| :--- | :---: | :---: | :--- |
| **流控与防丢包机制** | 默认 PFC（易发暂停风暴与死锁） | **链路层 Credit 信用流控（物理零丢包）** | **`ECN-First + DCQCN/RTTCC + PFC 保底 + 200ms Watchdog`** |
| **负载均衡与防哈希冲突** | 静态五元组哈希（大象流碰撞率高） | **自适应路由 (`AR`) + 交换机内归约 (`SHArP`)** | **逐包动态喷洒 (`Packet Spraying / DLB`) + 网卡乱序重排 (`OOO`)** |
| **512 卡 `All-to-All busbw` 效率** | **`54.0%` (`27.0 GB/s`)** | **`94.2%` (`47.1 GB/s`)** | **`92.8%` (`46.4 GB/s`，追平 IB 仅差 `1.4 pts`！）** |
| **512 卡网络 BOM 成本 (交换机+光模块)** | `$345.0万` | **`$646.0万`** | **`$378.0万`（比 InfiniBand 净省 `$268.0万 / -41.5%`）** |
| **网络运维生态与多租户隔离** | 标准 BGP/SONiC，但排障难 | 需专职 `ufm / opensm` IB 运维工程师 | **100% 复用标准云原生以太网 BGP/EVPN、VXLAN 多租户与 SONiC 工具链** |
| **架构师选型裁决** | **严禁直接用于生产大模型集群** | **预算充足的万卡级单一巨型预训练集群首选** | **企业级 64~4,096 卡推理、MoE PD 分离、多租户 MaaS 与后训练性价比之王** |

---

## 4. 生产落地核对清单（Pre-Production Architecture Checklist）

- [ ] **彻底关闭服务器主板 `PCIe ACS (Access Control Services)`**：若 BIOS 开启了 ACS，同机内部 GPU 与网卡之间的 P2P DMA 会被迫绕道 CPU Root Complex，导致 GPUDirect RDMA 带宽腰斩 `-60%`！
- [ ] **分离 RoCEv2 优先级队列（DSCP/PCP 隔离）**：将 `GPUDirect RDMA` 流量固定映射至无损队列 **`Priority 3 (DSCP 26)`**，将 `CNP`（拥塞通知包）映射至最高严格优先级队列 **`Priority 6 (DSCP 48)`**（绝不能让通知降速的信令包自己被堵在路上！）。
- [ ] **上线前必跑双基准门禁**：全集群同时运行 `nccl-tests all_reduce_perf -b 1G -e 8G` 与 `alltoall_perf -b 512M -e 4G` 满载烤机 2 小时，要求 **`busbw ≥ 45.0 GB/s`** 且交换机端口 **`PFC Pause Storm = 0`、`RDMA Retransmission < 10⁻⁶`**。
