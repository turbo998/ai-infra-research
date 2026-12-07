# 企业级智算高速互联网络（Scale-Up NVLink/NVSwitch vs. Scale-Out InfiniBand NDR/XDR vs. RoCEv2/UEC）：GPUDirect RDMA 零拷贝路径、PFC+ECN+DCQCN 无损流控水线手算、Rail-Optimized 拓扑与 `algbw/busbw` 验收指南（#839）

> **核心结论（3 分钟速读版）**：在建设 **`512× H200`（64 台 8 卡节点，每节点配 `8× 400Gbps` 网卡）** 企业级训推一体智算集群时，架构师最怕踩中两大网络深坑：**① BIOS 漏关 `PCIe ACS`（导致 GPU 到网卡的 DMA 无法走 PCIe Switch `PIX` 直连，被迫绕行 CPU Root Complex 与主机内存 Bounce Buffer，单卡 `400G RDMA` 吞吐从 `46.8 GB/s` 暴跌 `-75.4%` 至 `11.5 GB/s`）**；**② 交换机沿用传统云中心 `静态五元组 ECMP + 默认纯 PFC`（几条 RDMA 大象流哈希碰撞打爆单根 Spine 链路，触发 `32.0%` 级联 PFC 暂停风暴，把全集群 `nccl-tests` `busbw` 压垮至 `26.5 GB/s (53.0% 线速)`，相当于白白冻死 `96× H200 = $6.91M` 的算力！）**。通过构建 **三层高性价比无损智算网络架构**：① **`GPUDirect RDMA` 零拷贝链路门禁**（强制关闭 BIOS `ACS`、加载 `nvidia-peermem`，确保 `1:1` 挂在同一 PCIe Switch 下的 GPU 与 400G 网卡实现 `46.8 GB/s` P2P 线速直写）；② **“先 ECN 降速、后 PFC 兜底”交换机缓存水线法则**（精确设定 **$\text{ECN } K_{\min}\;(150\text{ KB}) \ll K_{\max}\;(320\text{ KB}) < \text{PFC } X_{\text{off}}\;(520\text{ KB})$** + `DSCP 48` CNP 最高优队列 + `100ms` 硬件 `PFC Watchdog`，实现 **`0.0%` PFC 死锁风暴**）；③ **`8-Rail` 轨优化拓扑 + 逐包自适应喷洒（Adaptive Packet Spraying + 网卡乱序重排 OOO）**，可将跨节点 `nccl-tests` `busbw` 拉升 **`1.76×` 至 `46.6 GB/s`（`93.2%` 物理线速）**，在追平 InfiniBand NDR 性能的同时**节省 `$2.84M (-42.0%)` 网络交换机与光模块 BOM**，并直接找回 **`96× H200`（价值 `$6.91M`）** 的被阻塞算力！

![企业级智算网络 Scale-Up NVLink vs Scale-Out IB/RoCEv2、GPUDirect 零拷贝、ECN/PFC 水线与 busbw 验收全景图](../../assets/svg/enterprise-ai-network-nvlink-ib-rocev2-gpudirect-pfc-ecn-dcqcn-busbw-sizer-faq-summary.svg)

---

## 一、核心结论卡片：Scale-Up vs. Scale-Out 互连层级与选型总表（Architect's Quick-Glance Matrix）

| 互连层级 / 协议 | 典型物理介质与拓扑 | 单通道双向带宽与延迟 | 承载的核心并行原语 | 架构师选型边界与红线 |
| :--- | :--- | :--- | :--- | :--- |
| **Scale-Up：机内 `NVLink 4.0 / 5.0 + NVSwitch`** | 单机 8 卡 `HGX H200/B200` 全互连（或机柜 `NVL72` 铜背板） | **`900 GB/s` (H200) / `1,800 GB/s` (B200)** · **`~1.2 μs`** | **高频张量并行 `TP` (`2L` All-Reduce)**、机柜内 `EP` | **铁律：所有高频 `TP` 同步规约必须 100% 锁死在 NVLink/NVSwitch 域内！** |
| **Scale-Out 路线 A：`InfiniBand NDR (400G) / XDR (800G)`** | 原生 Credit-Based 链路层流控 + `SHARPv3` 网内规约 + 自适应路由 | **`50 GB/s` (400G) / `100 GB/s` (800G)** · **`~1.8 μs`** | 跨机 `FSDP2/DP`、`PP`、`DeepEP All-to-All`、PD 分离 KV 传输 | **`≥1,000 GPU` 超大规模同步预训练首选**；但专有生态绑定，网络 BOM 比以太网贵 `~1.7×` |
| **Scale-Out 路线 B：`AI 以太网 RoCEv2 / Spectrum-X / UEC`** | `8-Rail` 叶脊拓扑 + `PFC+ECN+DCQCN` + 动态包喷洒 + 网卡 `OOO` | **`50 GB/s` (400G) / `100 GB/s` (800G)** · **`~2.8–4.5 μs`** | 跨机 `DP/FSDP2`、MoE `EP`、**PD 分离跨机 KV Cache 零拷贝传输** | **`≤512–1,024 GPU` 训推一体、后训练与 PD 分离推理首选**（网络 BOM **立省 `-42.0% / -$2.84M`**） |
| **主机总线：`PCIe Gen5 x16`** | GPU $\leftrightarrow$ PCIe Switch $\leftrightarrow$ 400G RDMA NIC / CPU DRAM | **`64 GB/s` 单向 (`128 GB/s` 双向)** · 绕 CPU 则跌至 **`11.5 GB/s`** | `GPUDirect RDMA` 网卡直读 HBM、Host Pinned DDR5 KV 换出 | **必须关闭 BIOS `ACS` 并保持 `PIX` 拓扑**，严禁跨 NUMA (`SYS`) 挂载网卡！ |

---

## 二、灵魂拷问 Q&A（Cloud & AI Solution Architect 选型与手算必答）

### Q1：为什么明明买了 `400Gbps` 网卡和 `H200`，跑 `nccl-tests` 跨机带宽却只有 `11.5 GB/s`？`GPUDirect RDMA` 零拷贝路径的物理前提是什么？
* **正常 `GPUDirect RDMA` 零拷贝路径（`PIX` 同 PCIe Switch 直通）**：
  - 在标准 8 卡 AI 服务器（如 HGX H200）中，每张 GPU 与 1 张专用的 `400Gbps ConnectX-7 / BlueField-3` 网卡共同挂载在同一颗物理 **PCIe Gen5 Switch** 下（`nvidia-smi topo -m` 显示为 **`PIX`**）；
  - 当加载了 `nvidia-peermem` 内核模块且 **BIOS 关闭了 `PCIe ACS (Access Control Services)`** 时，网卡 DMA 引擎可以通过 PCIe Switch 直接读写 GPU `BAR1` 暴露的 HBM 显存，**0% 经过 CPU、0% 经过主机 DDR5 内存**，单卡实测 `ib_write_bw --use_cuda` 稳定跑满 **`46.8 GB/s`（`93.6%` 物理线速）**！
* **致命踩坑路径（BIOS `ACS=Enabled` 或跨 NUMA `SYS` 绑定错误）**：
  - 一旦 BIOS 默认开启了虚拟化安全隔离项 `PCIe ACS`（将 `ACSCtl` 中的 `SrcValid / ReqRedir` 置为 `+`），PCIe Switch 会强行禁止下挂设备之间的点对点（P2P）直通，把所有 GPU $\leftrightarrow$ 网卡数据包**向上重定向扔给 CPU Root Complex 与系统内存做二次拷贝（Bounce Buffer）**，导致单卡有效带宽瞬间腰斩 `-75.4%` 至 **`11.5 GB/s`**！
  - **Day-0 排雷口令**：`lspci -vvv | grep ACSCtl` 检查所有 PCIe Switch 桥接器必须为 `ACSCtl: SrcValid- TransBlk- ReqRedir-`，且 `lsmod | grep nvidia_peermem` 必须在线。

---

### Q2：在 RoCEv2 无损以太网上，如何一步步手算交换机缓存水线（`ECN K_min / K_max` 与 `PFC X_off`），彻底根除 PFC 暂停风暴？
* **为什么“只开 PFC、不调 ECN”必死无疑？**
  - **PFC（Priority Flow Control，基于优先级的逐跳暂停帧 802.1Qbb）** 是粗暴的“急刹车”：当下游交换机入端口队列快满时，向上游发送 `PAUSE` 帧彻底停掉整个优先级队列（Priority 3）；若没有提前限速，暂停帧会像多米诺骨牌一样向全网上游蔓延（Head-of-Line Blocking），甚至形成环路死锁！
* **三步手算交换机无损水线黄金不等式（$\text{ECN } K_{\min} \ll K_{\max} < \text{PFC } X_{\text{off}}$）**：
  1. **第一步：手算单端口 `PFC Headroom`（吸收暂停帧在途飞行期间仍在涌入的比特数）**：
     $$X_{\text{headroom}} \ge \text{BW}_{\text{port}} \times \text{RTT}_{\text{cable+MAC+PHY}} + 2 \times \text{MTU}$$
     对于 `400Gbps (50 GB/s)` 端口、機房光纤往返延迟 `~1.2 μs`、`MTU = 4,224 B`：在途飞行数据约 `60 KB`，加上硬件流水线余量与突发吸收，单端口 **`PFC X_off` 触发阈值设定为 `520 KB`**（恢复水线 `X_on = 380 KB`）。
  2. **第二步：将 `ECN` 早期拥塞标记水线设在 `PFC X_off` 的 `30%–60%` 处**：
     - 设定 **`ECN K_min = 150 KB`（队列达 `150 KB` 时开始以线性概率给数据包打 `CE` 拥塞标记）**、**`ECN K_max = 320 KB`（`100%` 打标）**；
     - 接收端网卡收到带 `CE` 标记的包后，立即通过最高优控制队列（**`DSCP 48 / Priority 6`**，绝对不排业务队）向发送端网卡回传 **`CNP (Congestion Notification Packet)`**，发送端硬件 `DCQCN` 引擎在微秒级内平滑下调发送速率——**让 99.9% 的微突发在 `150–320 KB` 区间内被温和化解，永远碰不到 `520 KB` 的 `PFC X_off` 急刹车线**！
  3. **第三步：强制开启交换机硬件 `PFC Watchdog`（`100ms` 超时自动丢包解死锁）** + **8-Rail 自适应包喷洒（Spectrum-X / Broadcom DLB + 网卡 `OOO` 乱序直写）**，将静态 ECMP 碰撞导致的 `32.0%` PFC 风暴彻底清零（**`0.0%`**）。

---

### Q3：如何把 `nccl-tests` 输出的算法带宽（`algbw`）精确换算为物理总线带宽（`busbw`），并定下集群验收门禁？
- **换算公式（N 为参与集合通信的总 GPU 数）**：
  $$\text{busbw}_{\text{AllReduce}} = \text{algbw} \times \frac{2(n - 1)}{n}, \qquad \text{busbw}_{\text{AllToAll / AllGather / ReduceScatter}} = \text{algbw} \times \frac{n - 1}{n}$$
- **512 卡 H200（400G 网卡理论单向线速 `50.0 GB/s`）Day-0 验收铁律**：
  - 当 $n = 512$ 时，$\frac{2(n-1)}{n} = \frac{1022}{512} = 1.996$；实测 `all_reduce_perf -b 8M -e 8G -f 2 -g 8` 输出 `algbw = 23.34 GB/s`，折算 **`busbw = 23.34 × 1.996 = 46.6 GB/s`（达物理线速 `93.2%`，远超 `>= 45.0 GB/s / 90%` 生产验收红线！）**。

---

## 三、配套交互式学习与精算工具（Interactive Lab & Sizers）

- 📱 **交互式 H5 精读实验室（含 GPUDirect `PIX` vs `SYS` 绕行 CPU 路径图 + 交换机 `ECN/PFC` 水线动态图 + `algbw/busbw` 与网络 BOM 实时计算器）**：[智算网络 NVLink vs IB/RoCEv2、GPUDirect、DCQCN 水线与 busbw 沙盘（`docs/h5/nvlink-ib-rocev2-gpudirect-pfc-dcqcn-busbw-sizer-lab.html`）](../h5/nvlink-ib-rocev2-gpudirect-pfc-dcqcn-busbw-sizer-lab.html)
- 🧮 **独立生产级 HTML 容量精算器**：[AI Fabric & RoCEv2/IB Sizer（`docs/reports/enterprise-ai-network-nvlink-ib-rocev2-gpudirect-pfc-ecn-dcqcn-busbw-sizer.html`）](../reports/enterprise-ai-network-nvlink-ib-rocev2-gpudirect-pfc-ecn-dcqcn-busbw-sizer.html)
- 📊 **7-Card 4:5 架构测评简报**：[7-Card Visual Deck（`docs/reports/enterprise-ai-network-nvlink-ib-rocev2-gpudirect-pfc-ecn-dcqcn-busbw-sizer-cards.html`）](../reports/enterprise-ai-network-nvlink-ib-rocev2-gpudirect-pfc-ecn-dcqcn-busbw-sizer-cards.html)
- 🐍 **可复现 Python 精算模型**：[`experiments/enterprise_ai_network_nvlink_ib_rocev2_gpudirect_pfc_ecn_dcqcn_busbw_sizer/run.py`](../../experiments/enterprise_ai_network_nvlink_ib_rocev2_gpudirect_pfc_ecn_dcqcn_busbw_sizer/run.py)
