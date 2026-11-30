# 企业大模型智算高速网络架构选型与容量测算完全指南（#683）：Scale-Up（NVLink）vs. Scale-Out（400G/800G IB NDR vs. RoCEv2）、`algbw → busbw` 换算、双队列 DSCP 隔离与逐层 KV 传输沙盘

> **作者视角**：Cloud & AI Solution Architect（面向企业智算中心网络架构师、大模型推理平台负责人与基础设施容量规划团队）  
> **关联交互实验**：[`docs/h5/rdma-network-pd-kv-burst-alltoall-qos-sizer-lab.html`](../h5/rdma-network-pd-kv-burst-alltoall-qos-sizer-lab.html) · **可交互测算工具**：[`docs/reports/enterprise-rdma-network-pd-kv-burst-alltoall-qos-busbw-sizer.html`](../reports/enterprise-rdma-network-pd-kv-burst-alltoall-qos-busbw-sizer.html) · **7-Card 评测报告**：[`docs/reports/enterprise-rdma-network-pd-kv-burst-alltoall-qos-busbw-sizer-cards.html`](../reports/enterprise-rdma-network-pd-kv-burst-alltoall-qos-busbw-sizer-cards.html)

![企业 400G/800G 智算网络与 PD 分离 KV 传输架构图](../../assets/svg/enterprise-rdma-network-pd-kv-burst-alltoall-qos-busbw-faq-summary.svg)

---

## ⚡ 3 分钟核心结论卡片（Executive Takeaways）

1. **为什么传统云数据中心 `2:1` 收敛比 + 静态 5 元组 ECMP 的 RoCEv2 网络在跑“PD 分离 + MoE 推理”时会彻底崩盘？**
   在生产大模型推理集群中，网络上同时跑着两类截然相反的流量：**① Prefill→Decode (`P→D`) KV Cache RDMA Write 象流（Elephant Flows）**（单请求 `16K` 上下文 `FP8 KV` 达 **`1,342.18 MB`**，每块网卡瞬间突发 `58.72–167.77 MB`）；**② Decode 阶段跨节点 `Wide-EP All-to-All` / `TP` 鼠流（Mice Flows）**（单层仅 `128–520 KiB`，但要求每层通信延迟 `< 15 µs`）。若共用同一个 `RoCEv2` 优先级队列（如默认 `TC3`）且采用静态 ECMP，象流哈希碰撞会将交换机 MMU 队列瞬間打满至 **`18.45 MB`**，触发 **`1,420 次/分钟`** 的 `PFC XOFF` 反压风暴，导致 Decode `All-to-All` 遭遇队头阻塞（HoL Blocking），单层延迟从 `14.6 µs` 暴涨至 **`410.0 µs`**，系统 `P99 TPOT` 恶化至 **`68.5 ms`**（违约率高达 `58.4%`）。
2. **`algbw`（算法带宽）与 `busbw`（总线物理带宽）到底怎么换算？**
   很多架构师直接拿通信包大小除以网卡标称带宽算延迟，漏掉了集合通信原语的拓扑放大系数与网络效率折损：
   - **机内 NVLink 4/5 `NVLS / SHARP Tree AllReduce`**：硬件交换机网内规约，$\text{busbw} = \text{algbw} \times 1.00$；
   - **标准 `Ring AllReduce`**：双向环需传输 $2(N-1)/N$ 倍数据，$\text{busbw} = \text{algbw} \times \frac{2(N-1)}{N}$（$N=8$ 时为 `1.75×`）；
   - **`Sequence Parallel AllGather / ReduceScatter`**：$\text{busbw} = \text{algbw} \times \frac{N-1}{N}$（$N=8$ 时为 `0.875×`）；
   - **`MoE Wide-EP All-to-All`（Dispatch / Combine）**：$(E-1)/E$ 跨专家分发，$\text{busbw} = \text{algbw} \times \frac{E-1}{E}$（$E=32$ 时为 `0.9688×`）；
   - **`P→D` KV Cache 8 轨条带化 `GPUDirect RDMA Write`**：点对点同号轨道直传，$\text{busbw} = \text{algbw} \times 1.00$。
3. **1:1 轨道优化（Rail-Optimized）AI 以太网 RoCEv2（`Spectrum-X / UEC` 规范）如何以 `-34.4%` 综合 TCO 追平甚至反超 `400G InfiniBand NDR`？**
   通过 **① 8 轨 `1:1` 无收敛叶脊拓扑 + Flowlet/逐包动态负载均衡（DLB）**（将有效单卡总线带宽从 `21.4 GB/s` 提升至 **`45.6 GB/s` (`91.2%`)**）、**② 双 DSCP 硬件队列物理隔离**（Decode `All-to-All` 鼠流走 **`DSCP 46 -> TC6 Strict Priority`** 绝对优先转发；`P→D` KV 象流走 **`DSCP 26 -> TC3 DWRR + 极早期 ECN (Kmin=128KB, Kmax=1MB)`** 主动限速）以及 **③ `NIXL / Mooncake` 逐层异步 KV 传输流水线（Layer-Wise Async KV Pipeline）**（将 `88.5%` 的 KV 传输隐藏在 Prefill 80 层前向计算背后，裸露尾部传输耗时从 `35.62 ms` 压降至 **`4.09 ms`**），在 `320 QPS`（`16K` 输入）负载下：
   - **`P99 TTFT` 从 `1,480 ms` 降至 `235 ms`（提速 `6.30×`）**，比采用 Stop-and-Copy 的 `IB NDR`（`342 ms`）还快 **`31.3%`**；
   - **`P99 TPOT` 从 `68.5 ms` 降至 `14.8 ms`（降低 `4.63×`）**，`PFC` 死锁风暴归零；
   - **所需 H200 卡数从 `96 张`（Scheme A）或 `64 张`（Scheme B）降至 `48 张`（`16P + 32D`）**，年度 GPU + 网络总 TCO 仅 **`$970,752/yr`**（比 Scheme A 每年立省 **`$915,072`**，比 InfiniBand NDR 方案每年立省 **`$509,464`**）。

---

## 🔍 架构师灵魂拷问（6 大核心问题手算拆解）

### Q1：Scale-Up（`NVLink / NVSwitch`）与 Scale-Out（`InfiniBand / RoCEv2`）的物理边界在哪里？为什么绝对不能跨节点跑高频 `TP`？

| 互联层级 | 典型硬件形态 | 单 GPU 单向带宽 | 通信延迟量级 | 适用并行切分原语 | 架构红线 |
|---|---|---|---|---|---|
| **Scale-Up（机内 / 机柜内）** | `H200 NVLink 4`（8 卡）<br>`GB200 NVL72 NVLink 5`（72 卡） | **`450 GB/s`**（双向 `900 GB/s`）<br>**`900 GB/s`**（双向 `1,800 GB/s`） | **`0.6 – 1.5 µs`** | `TP=4/8`（每层 2 次 AllReduce）<br>机柜内 `Wide-EP=32/64` | `TP` 必须在同一 NVSwitch 域内完成 |
| **Scale-Out（跨节点 RDMA）** | `400G IB NDR / RoCEv2`（8 NIC/机）<br>`800G IB XDR / UEC`（8 NIC/机） | **`50 GB/s / NIC`**（整机 `400 GB/s`）<br>**`100 GB/s / NIC`**（整机 `800 GB/s`） | **`2.0 – 12.0 µs`** | `PD` 分离 KV Cache RDMA Write<br>跨节点 `PP`、`DP`、双层 `DeepEP` | 跨节点带宽比 NVLink 低 **`9×–18×`**，严禁跨节点裸跑 `TP` |

- **手算验证**：80 层大模型每生成一个 Decode Token 需执行 `160 次` `TP AllReduce`。若每次传输 `4 MB` 激活值，在机内 `NVLink 4`（`NVLS` 有效带宽 `760 GB/s`）上每步总耗时仅 $160 \times (4\text{ MB} / 760\text{ GB/s} + 1.2\ \mu\text{s}) \approx \mathbf{1.03\text{ ms}}$；一旦跨 `400G RoCEv2`（`45 GB/s`），每步通信耗时将暴涨至 $160 \times (4\text{ MB} / 45\text{ GB/s} + 8\ \mu\text{s}) \approx \mathbf{15.5\text{ ms}}$，直接吃穿 `20 ms TPOT` SLA！

---

### Q2：`GPUDirect RDMA` 零拷贝路径是如何工作的？为什么缺了 `PCIe ACS 关闭` 或 `peermem` 带宽会暴跌 `75%`？

1. **标准零拷贝路径（`HBM3e ↔ PCIe Gen5 Switch ↔ 400G RNIC ↔ 轨道叶交换机`）**：
   - 在典型 8 卡 H200 服务器中，每颗 GPU 与 1 张独立 `400G ConnectX-7 / BlueField-3` 网卡挂载在同一个本地 **PCIe Gen5 Switch** 下；
   - 开启 `nvidia-peermem` 并关闭 PCIe Access Control Services（`ACS Off`）后，`400G` 网卡可通过 `GPUDirect RDMA BAR1` 映射直接 DMA 读写本地 GPU `HBM3e` 中的 `PagedKV` 物理块，单卡实测带宽可达 **`45.6 – 47.5 GB/s`**（延迟 `< 2.5 µs`）。
2. **错误配置回退路径（`ACS On` 或跨 NUMA Root Complex Bounce Buffer）**：
   - 若虚拟化/BIOS 未关闭 `PCIe ACS`，P2P 事务会被强制路由回 CPU Root Complex 并经由 Host DDR5 内存拷贝中转，受限于 CPU PCIe Root Port 争抢与内存控制器带宽，有效吞吐会瞬间暴跌至 **`10.5 – 12.8 GB/s`**（缩水 **`75%`**），导致 `16K` 上下文 KV 传输延迟突破 `100 ms`。

---

### Q3：如何用公式精确手算五大集合通信原语的 `algbw → busbw` 与网络耗时？

设单次集合通信的消息总体积为 $M$（Bytes），参与通信的 GPU 数量为 $N$（或专家并行度 $E$），单卡实际可持续总线带宽为 $B_{\text{bus}}$（Bytes/s），基础网络往返建立延迟为 $\alpha$：

$$\text{algbw} = \frac{M}{T_{\text{comm}}}, \qquad \text{busbw} = \text{algbw} \times \kappa_{\text{primitive}} \implies T_{\text{comm}} = \alpha + \frac{M \cdot \kappa_{\text{primitive}}}{B_{\text{bus}}}$$

| 集合通信原语 | 拓扑放大系数 $\kappa_{\text{primitive}}$ | $N=8$（或 $E=32$）取值 | 典型单次负载 $M$ | 架构环境与实测 $B_{\text{bus}}$ | 单次耗时 $T_{\text{comm}}$ |
|---|---|---|---|---|---|
| **`TP AllReduce` (`NVLS / SHARP`)** | $\mathbf{1.00}$ | `1.0000×` | `32.0 MB` (Prefill) | `NVLink 4` (`762 GB/s`) | **`42.0 µs`** |
| **`TP AllReduce` (`Ring`)** | $\mathbf{\frac{2(N-1)}{N}}$ | `1.7500×` | `32.0 MB` (Prefill) | `NVLink 4` (`824 GB/s`) | **`68.0 µs`** |
| **`SP AllGather / ReduceScatter`** | $\mathbf{\frac{N-1}{N}}$ | `0.8750×` | `16.0 MB` | `400G RDMA` (`45.2 GB/s`) | **`310.0 µs`** |
| **`MoE Wide-EP All-to-All`** | $\mathbf{\frac{E-1}{E}}$ | `0.9688×` ($E=32$) | `0.52 MB` / layer | `400G RDMA` (`34.5 GB/s`) | **`14.6 µs`** |
| **`PD KV Cache RDMA Write`** | $\mathbf{1.00}$ (8-Rail 点对点) | `1.0000×` | `167.77 MB / NIC` (`16K` FP8) | `400G RDMA` (`45.6 GB/s`) | **`3,680 µs` (`3.68 ms`)** |

---

### Q4：为什么 `PD 分离 KV 传输` 必须与 `Decode All-to-All` 进行双 DSCP 队列隔离 + 极早期 ECN 调优？

在 `320 QPS`、`16K` 输入场景下，每次 Prefill 完成后需要把未命中 Prefix Cache 的增量 KV（平均 `469.76 MB/req`，P99 完全未命中时高达 **`1,342.18 MB/req`**，即每张网卡 **`167.77 MB`**）通过 RDMA Write 推送给 Decode 节点：
- **不隔离（Scheme A）的灾难链条**：`167.77 MB` 的大包突发以线速灌入交换机端口，由于静态 ECMP 哈希极化，交换机共享队列瞬间堆积至 `18.45 MB` 触发 `PFC XOFF` 暂停帧；此时正在同一端口排队的 **`520 KiB` Decode `All-to-All` 微秒级包**被完全堵死在队列尾部，单步 Decode 58 个 MoE 层累计网络停顿高达 **`23.78 ms/step`**！
- **`#683` 双队列 QoS + 极早期 ECN 黄金参数表（Scheme C）**：
  1. **`TC6`（`DSCP 46`）严苛优先级队列（Strict Priority, SP）**：仅承载 `< 256 KiB` 的 Decode `All-to-All` 与 `TP` 控制包，交换机硬件调度器无条件优先排空 `TC6`，队列深度常年 `< 48 KB`，**零 `PFC` 触发，单跳延迟 `< 2.8 µs`**；
  2. **`TC3`（`DSCP 26`）赤字加权轮询（`DWRR 70%`）+ 极早期 ECN（`K_min = 128 KB, K_max = 1,024 KB, P_max = 10%`）**：专用于承载 `P→D` KV Cache RDMA Write 象流。当交换机队列刚超过 `128 KB` 时立即打上 `ECN CE` 标记，由网卡 `DCQCN / ZTR-RTT` 硬件引擎在 **距离 `PFC` 阈值（`192 KB Headroom`）还有充足安全裕度时平滑降速**，既跑满 **`45.6 GB/s/NIC` (`91.2%`)** 带宽，又实现 **`0` 次 PFC 暂停风暴**；
  3. **硬件 `PFC Watchdog` 兜底（`50 ms` 超时丢包）**：防止任何异常网卡挂死导致反压向 Spine 层传染。

---

### Q5：逐层异步 KV 流水线（`Layer-Wise Async KV Pipeline`）是如何把 `35.6 ms` 的 KV 传输延迟压缩到 `4.09 ms` 的？

- **传统 Stop-and-Copy 模式（Scheme B）**：必须等 Prefill 节点把第 `1..80` 层全部算完（耗时约 `195 ms`），再一次性发起 `1.34 GB` 的整块 RDMA Write，网络传输耗时 **`35.62 ms`** 完全串行叠加在 `TTFT` 上；
- **`#683` 逐层流水线模式（`NIXL / Mooncake` Layer-Wise Async Pipeline，Scheme C）**：
  - 80 层大模型中，单层 `16K` FP8 KV 大小仅为 $1,342.18\text{ MB} / 80 = \mathbf{16.78\text{ MB}}$（每张网卡仅 **`2.10 MB/layer`**，线速传输耗时仅 **`46 µs/layer`**）；
  - 当 Prefill GPU 算完第 $l$ 层 Attention 生成 KV 块后，立即通过异步 CUDA Stream / `NIXL` 触发第 $l$ 层 RDMA Write，同时 GPU 继续计算第 $l+1$ 层；
  - 前 `79` 层的 KV 传输（加上并发突发排队共 **`88.5%`** 的传输量）被完全隐藏在 Prefill 计算时间窗内，**只有第 80 层及尾部排队余量（`4.09 ms`）暴露在关键路径上**，直接将暴露 KV 传输耗时削减 **`-88.5%`**（相比 Scheme A 的 `59.80 ms` 削减 **`-93.16%`**）！

---

### Q6：三套智算网络架构方案（Scheme A vs. B vs. C）端到端容量与 TCO 选型矩阵

| 评估维度 | Scheme A：`2:1` 收敛比标准 RoCEv2<br>（静态 ECMP + 单队列共享） | Scheme B：`1:1` 轨道优化 `400G IB NDR`<br>（AR 自适应路由 + VL0/1 + 整块传输） | Scheme C（`#683` 推荐）：`1:1` 轨道优化 `400G AI RoCEv2`<br>（`DLB + TC6/TC3 双队列隔离 + 逐层 KV 流水线`） |
|---|---|---|---|
| **叶脊拓扑与收敛比** | `2:1` 收敛比传统 Leaf-Spine | `1:1` 无阻塞 Rail-Optimized Fat-Tree | **`1:1` 无阻塞 Rail-Optimized AI Ethernet（8 Rails）** |
| **负载均衡机制** | 静态 5 元组哈希 ECMP | InfiniBand 硬件自适应路由（AR） | **Flowlet / 逐包喷洒动态负载均衡（DLB）** |
| **象鼠流隔离与流控** | 单队列混跑（`TC3`），被动触发 PFC | 硬件虚拟通道（`VL0` 鼠流 / `VL1` 象流） | **`TC6`（DSCP 46 SP 鼠流）+ `TC3`（DSCP 26 Early-ECN 象流）** |
| **单卡有效总线带宽 (`busbw`)** | `21.4 GB/s`（效率 `42.8%`） | **`47.1 GB/s`（效率 `94.2%`）** | **`45.6 GB/s`（效率 `91.2%`，提升 `2.13×`）** |
| **交换机峰值队列 / PFC 暂停** | `18,450 KB` / `1,420 次/分` ✕ | `420 KB` / `0 次/分` | **`380 KB`（`-97.94%`）/ `0 次/分` ✓** |
| **裸露 `P→D` KV P99 传输耗时** | `59.80 ms`（串行阻塞） | `35.62 ms`（串行整块） | **`4.09 ms`（`88.5%` 逐层计算重叠，`-93.16%`）** |
| **Decode `All-to-All` 单层 P99** | `410.0 µs / layer`（HoL 阻塞） | `13.8 µs / layer` | **`14.6 µs / layer`（单步仅 `0.85 ms`）** |
| **系统 `P99 TTFT` / `P99 TPOT`** | `1,480 ms` / `68.5 ms` ✕ | `342 ms` / `16.4 ms` | **`235 ms`（快 `6.30×`）/ `14.8 ms`（低 `4.63×`）** |
| **SLA 达标有效吞吐 (`Goodput`)** | `41.6%` | `96.8%` | **`99.5%` ✓** |
| **承载 `320 QPS` 所需 H200 规模** | `96× H200`（`32P + 64D`，12 节点） | `64× H200`（`24P + 40D`，8 节点） | **`48× H200`（`16P + 32D`，6 节点，省卡 `-50.0%`）** |
| **年度 GPU + 网络综合 TCO** | `$1,885,824 / yr` | `$1,480,216 / yr`（IB 网络年化 `$415K`） | **`$970,752 / yr`（立省 `$915,072/yr` vs A，省 `$509,464/yr` vs B）** |

---

## 🛠️ 生产落地 Checklist（AI 智算网络架构师必查 8 项）

- [ ] **1. 8 轨 `1:1` 同号网卡归属（Rail Alignment）**：确认每台 8 卡服务器的 `GPU 0..7` 分别通过本地 PCIe Gen5 Switch 1:1 绑定至 `NIC 0..7`，且所有节点的 `NIC k` 接入同一台 `Rail Leaf Switch k`，实现同号 GPU 跨机 KV 传输 **1 跳（Single-Hop Leaf）直达**，无需绕行 Spine。
- [ ] **2. 关闭 PCIe ACS 与启用 `nvidia-peermem`**：在所有计算节点验证 `lspci -vvv | grep ACSCtl` 为 `SrcValid-`，并加载 `nvidia-peermem` 内核模块，确保 `GPUDirect RDMA` 实测单卡 `ib_write_bw` 达到 **`>= 45.0 GB/s`**。
- [ ] **3. 双 DSCP / Traffic Class 硬件队列映射**：
  - 将 `DeepEP / NCCL` 跨机 `All-to-All` 与 `TP` 通信配置为 `NCCL_IB_TC=184`（对应 `DSCP 46 -> TC6 Strict Priority`）；
  - 将 `Mooncake / NIXL` 的 `P→D` KV Cache 传输 QP 配置为 `DSCP 26 -> TC3 DWRR (70%)`。
- [ ] **4. 极早期 ECN 水位线（Early ECN WRED）调优**：在 `TC3` 队列上将 `K_min` 设为 **`128 KB`**、`K_max` 设为 **`1,024 KB`**、`P_max = 10%`，确保在队列触及 `PFC XOFF` 阈值前由 `DCQCN` 硬件完成平滑限速。
- [ ] **5. 开启交换机动态负载均衡（Flowlet DLB / Packet Spraying）**：在 `Spectrum-X / Tomahawk 5` 叶脊交换机上启用基于队列负载感知的 Flowlet 切换或逐包喷洒（配合 `ConnectX-7 / BlueField-3` 硬件乱序重排 `Out-of-Order Direct Data Placement`），彻底消除静态 ECMP 哈希极化。
- [ ] **6. 开启 `NIXL / Mooncake` 逐层异步 KV 传输**：禁止使用 `Prefill` 完全结束后的阻塞式整块拷贝，改为按层注册 `PagedKV` 块并在每层 Attention 结束时异步触发 `RDMA Write`。
- [ ] **7. 启用硬件 `PFC Watchdog`（`50 ms` 死锁熔断）**：在所有 Leaf/Spine 端口配置 `PFC Watchdog = 50 ms` 自动丢包恢复，严防坏卡锁死整张 RDMA 平面。
- [ ] **8. 上线前 `busbw` 与混合流量压测验收**：使用 `nccl-tests` 验证 `All-to-All` ($E=32$) 混合 `perftest ib_write_bw` 背景流量下的 `P99` 抖动，确保背景打满 `40 GB/s/NIC` KV 写流量时，`TC6` 队列的 `All-to-All` P99 延迟增幅 **`< 15%`**（`< 16 µs/layer`）。
