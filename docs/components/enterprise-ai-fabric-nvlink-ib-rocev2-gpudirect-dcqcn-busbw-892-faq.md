# 企业级智算高速互联网络全解：Scale-Up（`NVLink / NVSwitch / NVL72`）vs. Scale-Out（`InfiniBand` vs. `RoCEv2 / UEC`）、`GPUDirect RDMA` 零拷贝排雷、`PFC+ECN+DCQCN` 水线手算与 `algbw/busbw` 验收指南（`#892`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-faq.en.md`)](enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#507`)**: **[打开 NVLink vs. IB/RoCEv2、GPUDirect 零拷贝、PFC/ECN 水线与 busbw 换算 H5 沙盘](../h5/ai-fabric-nvlink-ib-rocev2-gpudirect-busbw-892-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-sizer.html](../reports/enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-cards.html](../reports/enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [InfiniBand vs. RoCEv2 选型标杆](ib-vs-ethernet-roce-selection-faq.md) · [PD 分离与跨机 KV RDMA 手算 (`#890`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq.md) · [TP/PP/DP/EP 并行与投机解码 (`#891`)](enterprise-parallelism-tp-pp-dp-ep-speculative-fp8-dense-moe-891-faq.md)

![Enterprise AI High-Speed Fabric NVLink vs IB/RoCEv2, GPUDirect RDMA & busbw Summary](../../assets/svg/enterprise-ai-fabric-nvlink-ib-rocev2-gpudirect-dcqcn-busbw-892-faq-summary.svg)

---

## 📌 核心结论速览（Executive Summary）

在百卡至万卡级智算集群建设中，网络故障或配置失误会直接将昂贵 GPU 的有效利用率（MFU / Goodput）腰斩。面向 Cloud & AI Solution Architect，本篇把 **Scale-Up vs. Scale-Out 物理边界、GPUDirect RDMA 零拷贝排雷、RoCEv2 无损流控水线手算、Rail-Optimized 拓扑与 `algbw/busbw` 验收公式** 濃縮为三大核心准则：

1. **Scale-Up（`NVLink / NVSwitch`）与 Scale-Out（`InfiniBand / RoCEv2`）存在 `18×` 带宽悬崖与 `5×` 延迟断层**：
   - **机内/超节点 Scale-Up（NVLink 4 `900 GB/s` / NVLink 5 `1,800 GB/s`，延迟 `~0.6 μs`）** 专为高频全同步的 **`TP`（每词 `122–160` 次 All-Reduce）** 和超节点内 **`Expert-EP`** 设计；
   - **跨机 Scale-Out（`400G/800G` IB 或 RoCEv2，单卡 `50–100 GB/s`，延迟 `~2.0–5.0 μs`）** 带宽比 NVLink 低 **`18 倍`**，仅能承载 **训练 `FSDP/DP`、流水线 `PP`、MoE 双微批重叠 `EP` 以及推理 `PD 分离` 单边 KV 传输**。
2. **头号隐形性能杀手：服务器 BIOS 未关 `PCIe ACS` 导致 `GPUDirect RDMA` 退化为 CPU 内存中转（降速 `-72.6%`）**：
   - 正常情况下，每张 GPU 与同 PCIe Switch 下的 `400G` 网卡（`PIX` 拓扑）通过 BAR1 P2P 直读 HBM，实测 `nccl-tests` 总线带宽 **`busbw = 46.8 GB/s`（达 `93.6%` 物理线速）**；一旦 BIOS 默认开启 `ACS (Access Control Services)`，所有 P2P 包被强行劫持到 CPU Root Complex（`SYS` 路径），`busbw` 暴跌至 **`12.8 GB/s`（损失 `-72.6%`）**！
3. **RoCEv2 无损调优铁律：交换机缓存必须满足 $\text{ECN } K_{\min}(150\text{KB}) \ll K_{\max}(320\text{KB}) < \text{PFC } X_{\text{off}}(520\text{KB})$**：
   - 让 ECN 显式拥塞标记在队列轻度积压（`150 KB`）时提前通知发送端网卡（DCQCN）平滑降速，把 PFC 暂停帧（`520 KB`）作为最后一道防丢包底线，并强制开启交换机硬件 **`200 ms PFC Watchdog`**，在 `512× H200` 集群上实现 **`0.0%` PFC 死锁风暴**，比全套 InfiniBand **节省 `$2.84M (-42.0%)` 网络 BOM**，同时解救出因网络阻塞浪费的 **`96× H200`（价值 `$6.91M`）**。

| 核心指标（`512× H200` 8-Rail 智算集群验收与 3 年 TCO） | ⛔ 反模式：BIOS `ACS=On` + 未调优静态 ECMP RoCEv2（`PFC 先于 ECN`） | 💎 方案 A：全套 `400G InfiniBand NDR`（Quantum-2 + SHARP） | ✅ 方案 B（推荐）：`8-Rail RoCEv2 + GPUDirect PIX + ECN<PFC + NCCL PXN/包喷洒` | 架构收益与选型依据 |
| :--- | :--- | :--- | :--- | :--- |
| **`nccl-tests` 跨机 `All-Reduce busbw`** | `12.8 GB/s`（掉入 `SYS` 主存拷贝 + PFC 暂停风暴） | `48.2 GB/s`（`96.4%` 线速） | **`46.8 GB/s`（`93.6%` 线速，与 IB 差距 `<3%`）** | **有效通信带宽提升 `3.66×`** |
| **端到端 GPU-to-GPU RDMA 延迟** | `28.5 μs`（含队列排队与 Go-Back-N 重传） | `1.8 μs` | **`2.6 μs`（零 CPU 介入，硬件 RoCEv2 直通）** | **延迟压降 `10.96×`** |
| **全年 PFC 死锁 / 端口假死事故率** | `14.2%`（微突发引发级联反压死锁） | `0.0%`（原生 Credit 流控） | **`0.0%`（`ECN 150KB` 提前降速 + `200ms Watchdog`）** | **彻底根除无损以太网死锁** |
| **网络交换机与光模块 BOM（CapEx）** | `$3.92M`（但阻塞浪费 `96× H200 = $6.91M`） | `$6.76M`（专有生态溢价） | **`$3.92M`（配合 `75% DAC/AEC/LPO` 光铜混配）** | **比 IB 净省 `$2.84M (-42.0%)` 网络 CapEx** |

---

## Q1：Scale-Up（NVLink/NVSwitch）与 Scale-Out（IB/RoCEv2）到底差多少倍？全栈带宽延迟阶梯怎么记？

架构师在评审并行切分与集群拓扑时，脑中必须有一张清晰的 **五级互连带宽与延迟量级表**：

| 互连层级 | 典型硬件与协议 | 单卡双向/单向带宽 | 端到端延迟 | 相比 HBM3e 衰减 | 允许承载的算子与并行原语 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L0：片上显存（HBM）** | H200 HBM3e / B200 HBM3e | **`4,800 – 8,000 GB/s`** | `~0.1 μs` | `1.0×`（基准） | Attention KV 逐词读取、权重遍历、算子融合 |
| **L1：机内/超节点 Scale-Up** | HGX 8卡 NVSwitch（NVLink 4/5）<br/>GB200 NVL72 铜背板（MNNVL） | **`900 GB/s`（Hopper）**<br/>**`1,800 GB/s`（Blackwell）** | **`~0.6 – 1.2 μs`** | `5.3×` | **张量并行 `TP=4/8`**、机内 `Ulysses SP`、NVL72 超节点内 `EP=36/72` |
| **L2：主机内部总线** | PCIe Gen5 x16（单向 `64 GB/s`） | `64 GB/s`（双向 `128 GB/s`） | `~1.5 – 2.5 μs` | `75×` | GPU ↔ 同 Root Complex 网卡 `PIX` 直通、Host Pinned DDR5 二级 KV 换出 |
| **L3：跨机 Scale-Out（无损 RDMA）** | `400G / 800G` InfiniBand NDR/XDR<br/>`400G / 800G` RoCEv2 / Spectrum-X / UEC | **`50 GB/s`（400G 单卡）**<br/>**`100 GB/s`（800G 单卡）** | **`~1.8 – 3.5 μs`** | **`96×`（比 NVLink 慢 `18×`！）** | **训练 `FSDP2/DP`、跨机 `PP`、MoE 双微批重叠 `DeepEP`、PD 分离 KV `RDMA Write`** |
| **L4：传统数据中心 TCP/IP** | `25G / 100G` 标准内核态 TCP Socket | `3 – 10 GB/s` | `25 – 80+ μs` | `500–1,000×` | 仅限南北向 HTTP/SSE API 网关、对象存储拉取与 K8s 控制面（**严禁跑 GPU 集合通信**） |

---

## Q2：什么是 GPUDirect RDMA？如何一眼揪出让带宽暴跌 72.6% 的 `PCIe ACS` 陷阱？

### 一、GPUDirect RDMA 零拷贝路径 vs. `ACS=On` 绕行 CPU 陷阱

```mermaid
flowchart LR
    subgraph Bad["⛔ 故障路径 (BIOS ACS=On · nvidia-smi topo 显示 SYS · busbw 仅 12.8 GB/s)"]
        G1["GPU 0 HBM3e"] -->|"1. PCIe Switch 拦截并强行上送"| RC["CPU Root Complex / QPI 总线<br/>(争抢主存带宽 + 高延迟)"]
        RC -->|"2. 绕行下发"| N1["400G RoCEv2 / IB 网卡"]
    end

    subgraph Good["✅ 生产零拷贝路径 (BIOS ACS=Disabled · nvidia-smi topo 显示 PIX · busbw 达 46.8 GB/s)"]
        G2["GPU 0 HBM3e (BAR1 映射)"] <-->|"GPUDirect RDMA P2P 直通 PCIe Switch<br/>0 CPU 拷贝 · 0 主存占用 · 2.6 μs"| N2["同 PCIe Switch 400G 智能网卡<br/>(ConnectX-7 / ConnectX-8 / BlueField-3)"]
    end
```

- **Day-0 必检口令**：登录任意 GPU 节点运行 `nvidia-smi topo -m`，检查 `GPU0–GPU7` 与对应 `mlx5_0–mlx5_7` 网卡交叉格子的标识：
  - 若显示 **`PIX`**（穿过单个 PCIe Switch 直连）：说明 GPUDirect P2P 正常；
  - 若显示 **`NODE`** 或 **`SYS`**（穿过 NUMA 或 QPI/UPI）：立即检查 BIOS 中 `ACS (Access Control Services)` 是否未关闭，或在 Linux 启动后执行硬件寄存器关闭脚本，否则 `400G` 网卡永远跑不出超过 `15 GB/s` 的带宽！

---

## Q3：RoCEv2 无损以太网的 `PFC + ECN + DCQCN` 水线怎么手算？为什么乱配会引发全网死锁？

### 一、交换机端口缓冲区的三道黄金水线公式

在 RoCEv2 中，**ECN（显式拥塞通知，三层 IP 头部标记）** 负责“温柔踩刹车”，**PFC（基于优先级的流控，二层 `802.1Qbb` Pause 帧）** 负责“紧急拉手刹防丢包”。**黄金铁律是：必须让 ECN 远远早于 PFC 触发！**

$$\text{ECN } K_{\min} \ll \text{ECN } K_{\max} < \text{PFC } X_{\text{off}} < \text{Port Buffer Limit}$$

1. **手算 PFC 吸收在途飞行字节（Headroom $B_{\text{hdrm}}$）**：
   当下游交换机发出 `PFC Pause (XOFF)` 帧传回上游网卡并生效前，链路上已经在飞的字节必须被交换机 Headroom 完全吞下，否则必然丢包触发 Go-Back-N 重传雪崩：
   $$B_{\text{hdrm}} \ge 2 \times \text{RTT}_{\text{hop}} \times BW_{\text{port}} + \text{MTU}$$
   以 `400GbE`（$BW = 50\text{ GB/s} = 50\text{ B/ns}$）、单跳光纤+ASIC 往返 $\text{RTT}_{\text{hop}} \approx 1,800\text{ ns}$ 手算：
   $$B_{\text{hdrm, min}} = 2 \times 1,800\text{ ns} \times 50\text{ B/ns} + 4,200\text{ B} \approx \mathbf{184.2\text{ KB}} \quad \text{（生产安全预留设为 }\mathbf{256\text{–}320\text{ KB}}\text{）}$$
2. **400GbE AI 交换机（如 Tomahawk 5 / Spectrum-4）标准生产水线配置**：
   - **`ECN K_min = 150 KB`**：队列刚超过 `3 μs` 排队深度即开始以概率打 ECN 标；
   - **`ECN K_max = 320 KB`（$P_{\max} = 20\%$）**：队列达 `320 KB` 时高频通知发送端网卡（DCQCN）平滑下调发送速率；
   - **`PFC X_off = 520 KB` / `X_on = 380 KB`**：仅在极端 Incast 瞬态突破 `520 KB` 时才发暂停帧；
   - **`PFC Watchdog = 200 ms`**：一旦某个异常网卡持续暂停某队列超过 `200 ms`，交换机自动将该端口队列切换为丢包/清空模式，**100% 阻断级联反压死锁扩散到 Spine 层**！

---

## Q4：`Rail-Optimized`（轨优化拓扑）为什么比传统三层胖树省钱又快？`nccl-tests` 的 `algbw` 与 `busbw` 怎么换算？

### 一、8-Rail 轨优化叶脊拓扑 + `NCCL PXN`

- **传统服务器做法**：1 台 8 卡服务器的 8 张网卡连在同一个机柜顶（ToR）交换机上，跨机通信必须经过 Spine 层；
- **8-Rail 轨优化（Rail-Optimized）做法**：将所有服务器的 `GPU 0` 全部连入 `Rail-0 Leaf` 交换机，`GPU 1` 全部连入 `Rail-1 Leaf`……配合 **`NCCL PXN`（跨轨 NVLink 借道转发）**，当服务器 A 的 `GPU 0` 要发数据给服务器 B 的 `GPU 3` 时，先在服务器 A 内部走 `900 GB/s NVSwitch` 传给本机 `GPU 3`，再由 `Rail-3 Leaf` **1 跳直达**服务器 B 的 `GPU 3`！**高达 `88.5%` 的跨机流量在 Leaf 层 1 跳闭环，不穿 Spine，光模块与 Spine 交换机 CapEx 直降 `42%`！**

### 二、集群交付验收必考题：`algbw`（算法带宽）与 `busbw`（总线带宽）精确换算公式

跑完 `all_reduce_perf -b 8M -e 8G -f 2 -g 8` 后，报告里有两个数字：`algbw` 与 `busbw`。**验收网卡是否跑满物理线速，唯一看的是 `busbw`！**

设参与集合通信的总 GPU 数为 $N$，待归约张量字节数为 $S$，实测耗时为 $t$：
- **算法带宽（Algorithmic Bandwidth）**：$\text{algbw} = \frac{S}{t}$
- **Ring All-Reduce 总线带宽（Bus Bandwidth）**（需要完成 1 次 Reduce-Scatter + 1 次 All-Gather，单卡实际收发数据量为 $2 \cdot \frac{N-1}{N} \cdot S$）：
  $$\text{busbw}_{\text{AllReduce}} = \text{algbw} \times \frac{2(N - 1)}{N}$$
- **All-to-All / All-Gather / Reduce-Scatter 总线带宽**：
  $$\text{busbw}_{\text{AllToAll}} = \text{algbw} \times \frac{N - 1}{N}$$

**手算算例**：在 $N = 64$ 张 `400GbE`（单卡理论线速 `50.0 GB/s`）GPU 上跑 `All-Reduce`，若测得 `algbw = 23.77 GB/s`，则实际总线带宽为：
$$\text{busbw} = 23.77 \times \frac{2 \times 63}{64} = 23.77 \times 1.96875 = \mathbf{46.80\text{ GB/s}} \quad (\text{线速达标率 } \mathbf{93.6\% \ge 90\%}\text{ 验收通过！})$$

---

## ✅ 生产落地核对清单（SA Production Readiness Checklist）

- [ ] **GPUDirect P2P 拓扑门禁**：上线前在所有节点执行 `nvidia-smi topo -m`，确保每张 GPU 与配对 RDMA 网卡为 **`PIX`**，BIOS 强制关闭 **`PCIe ACS`**；
- [ ] **RoCEv2 无损水线与双 DSCP 隔离**：配置 $\text{ECN } K_{\min}(150\text{KB}) \ll \text{PFC } X_{\text{off}}(520\text{KB})$ + `200ms PFC Watchdog`，并将训练/MoE 集合通信（`DSCP 26 / Priority 3`）与 PD 分离 KV 传输（`DSCP 34 / Priority 4`）分队列隔离；
- [ ] **启用 `NCCL PXN` 与自适应路由/包喷洒**：在 8-Rail 拓扑中开启 `NCCL_PXN_DISABLE=0` 与交换机 DLB / Packet Spraying，消除静态五元组 ECMP 哈希极化；
- [ ] **`busbw ≥ 90%` 线速准入门禁**：单机 8 卡 NVLink 要求 `busbw ≥ 360 GB/s`（H100/H200），跨机 `400G` RDMA 要求 `All-Reduce busbw ≥ 45.0 GB/s`。
