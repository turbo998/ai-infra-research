# 企业级智算集群调度与 GPU 虚拟化选型指南：Slurm vs. Kubernetes (Kueue / Volcano / KAI) vs. MIG / MPS / HAMi 切卡潮汐复用与 TCO 精算

> **导读 / 适用读者**：本文面向规划**企业统一 AI 智算底座、多租户推理与微调共享池、以及 Kubernetes 异构算力调度平台**的 **Cloud & AI Solution Architect**。全文严格从**集群调度器选型（`Slurm` vs. `K8s Kueue / Volcano / NVIDIA KAI`）、网络拓扑感知调度（`TAS` + `K8s DRA`）、GPU 切卡虚拟化方案对比（硬件级 `MIG` vs. `CUDA MPS` vs. 软件劫持 `HAMi / vCUDA`）与昼夜训推潮汐借用（Tidal Preemption）容量精算**出发，彻底讲透：**为什么企业把在线推理池（`64× H200`）、离线微调池（`64× H200`）与小模型池（`16× H200`）物理割裂建群，会导致全天平均 GPU 利用率跌至 `38.5%` 并烧掉 `144× H200`（`$10.37M`）？为什么生产环境严禁使用基于 `LD_PRELOAD` 软件劫持的 `vCUDA` 多租户切卡（单容器 OOM/Xid 导致整卡 `100%` 陪葬）？如何通过“`K8s + Kueue TAS + DRA` 昼夜潮汐抢占池（`64× H200`）+ `4× H200` 硬件 `MIG 1g.18gb` 隔离切卡（承接 28 个小模型，`0.0%` 故障传染）”，将总卡数从 `144` 张压降至 `68` 张（立省 `76× H200` / `$5.47M` / `-52.8%`）？**
> - **英文伴侣版本 (English Companion)**：[Enterprise GPU Cluster Orchestration & Virtualization Selection: Slurm vs. K8s Kueue/Volcano + MIG/HAMi Tidal Sizer](./enterprise-gpu-cluster-orchestration-slurm-vs-k8s-kueue-volcano-mig-hami-sizer-faq.en.md)
> - **交互式 H5 学习页 (`#474`)**：[gpu-cluster-orchestration-slurm-k8s-kueue-mig-hami-lab.html](../h5/gpu-cluster-orchestration-slurm-k8s-kueue-mig-hami-lab.html)
> - **独立 HTML 计算器**：[enterprise-gpu-cluster-orchestration-slurm-vs-k8s-kueue-volcano-mig-hami-sizer.html](../reports/enterprise-gpu-cluster-orchestration-slurm-vs-k8s-kueue-volcano-mig-hami-sizer.html)
> - **7-Card 4:5 视觉报告**：[enterprise-gpu-cluster-orchestration-slurm-vs-k8s-kueue-volcano-mig-hami-sizer-cards.html](../reports/enterprise-gpu-cluster-orchestration-slurm-vs-k8s-kueue-volcano-mig-hami-sizer-cards.html)

![Enterprise GPU Cluster Orchestration Architecture Summary](../../assets/svg/enterprise-gpu-cluster-orchestration-slurm-vs-k8s-kueue-volcano-mig-hami-sizer-faq-summary.svg)

---

## 一、Executive Summary：3 分钟看懂核心结论

| 核心决策指标（日间 `64卡` 推理峰值 + 夜间 `64卡` 微调评测 + `28个` 辅助小模型） | ⛔ 反模式：烟囱式物理分池 + 默认 `kube-scheduler` + 一模一卡 / 软件 `vCUDA` | 🧱 方案 A：传统 HPC `Slurm` 独立集群 + 静态 K8s 推理集群 | ✅ 方案 B（推荐）：`K8s + Kueue TAS / KAI + DRA + 硬件 MIG + 昼夜潮汐复用` | 架构收益 / 选型依据 |
| :--- | :--- | :--- | :--- | :--- |
| **总 GPU 卡数需求（`H200`）** | `64 (推理) + 64 (微调) + 16 (小模型) = 144× H200` | `128× H200`（训推物理隔离无法跨栈弹性借用） | **`64 (潮汐训推共用) + 4 (硬件 MIG 28切片) = 68× H200`** | **缩减 `76× H200`（`-52.8%`）** |
| **全集群 24 小时平均 GPU 利用率** | `38.5%`（推理夜间闲置 80%，小模型独占整卡利用率 `<12%`） | `44.0%` | **`84.6%`**（日间保在线 SLA，夜间自动出借空闲卡跑 LoRA/Batch） | **利用率翻倍（`+46.1 pts`）** |
| **小模型切卡跨租户故障爆炸半径** | `100.0%`（软件 `LD_PRELOAD` 劫持共享单 Context，单 Pod Xid 整卡崩溃） | 不支持细粒度容器切卡 | **`0.0%`（生产用硬件 `MIG 1g.18gb` 独立显存控制器与 Crossbar）** | **彻底根除多租户 Noisy Neighbor** |
| **多机 `TP=8 / EP=16` 网络拓扑亲和度** | 随机跨 Spine 打散（集合通信延迟恶化 `+240%`） | ✅ 原生 ` topology/tree` 强亲和 | **✅ `Kueue TAS + K8s DRA` `100%` 锁定同 NVSwitch / 同 Leaf 交换机** | **兼顾云原生弹性与 RDMA 零跳局部性** |
| **3 年总拥有成本（GPU TCO）** | **`$10.37M`** | `$9.22M` | **`$4.90M`** | **3 年立省 `$5.47M`（`-52.8%`）** |

---

## 二、为什么“烟囱式训推分池 + 软件劫持切卡”会让企业智算中心既浪费又脆弱？

```mermaid
flowchart LR
    subgraph Bad["⛔ 反模式：烟囱分池 + 默认 K8s 调度 + 软件 vCUDA 切卡 (144× H200 = $10.37M)"]
        B1["推理池 64卡 (夜间闲置 80%)<br/>微调池 64卡 (白天排队)<br/>小模型 16卡 (利用率 <12%)"] --> B2["默认 kube-scheduler 不懂 NVLink/Leaf<br/>把 TP=8/EP=16 跨机柜随机打散"]
        B2 --> B3["软件 LD_PRELOAD vCUDA 切卡<br/>单租户 OOM/Xid 导致整卡全崩<br/>烧掉 144× H200 ($10.37M)"]
    end
    subgraph Good["✅ 生产范式：K8s Kueue TAS + DRA + 硬件 MIG + 昼夜潮汐复用 (68× H200 = $4.90M)"]
        G1["昼夜潮汐共享池 (64× H200)<br/>日间 Priority-100 推理保 SLA<br/>夜间闲置 48卡自动出借微调/评测"] --> G2["硬件 MIG 1g.18gb 专池 (4× H200)<br/>切出 28 个硬件隔离切片承载小模型<br/>0.0% 跨租户故障传染"]
        G2 --> G3["Kueue TAS + K8s DRA 拓扑绑定<br/>100% 锁定同机 NVLink 与同 Leaf RDMA<br/>利用率 84.6% · 立省 $5.47M"]
    end
```

### 灵魂拷问 1：`Slurm` vs. `Kubernetes + Kueue / Volcano / NVIDIA KAI`，企业到底该如何选型？
- **工程边界结论**：
  1. **何时选 `Slurm`（或 `Slinky` Slurm-on-K8s）**：当团队是纯粹的**千卡级预训练科研实验室（Foundation Model Pre-Training）**，作业全部是 `sbatch` 同步 MPI 巨型任务，不需要微服务网关、自动扩缩容（HPA/KEDA）或多租户在线推理 API 时，`Slurm` 的启动延迟与拓扑调度最纯粹；
  2. **何时选 `Kubernetes + Kueue TAS / Volcano / NVIDIA KAI Scheduler`（`95%` 企业首选）**：企业 AI 平台的核心痛点是**“日间在线推理高峰（09:00–21:00）与夜间离线微调/批量评测（21:00–09:00）的潮汐错峰复用”**。通过统一 K8s 底座配合 **`Kueue Cohort Borrowing + Preemption`**：
     - **白天**：在线 `vLLM / Dynamo` 推理副本拥有高优先级（`Priority=100`），随时秒级抢占并回收借出的算力；
     - **夜晚**：当在线流量回落，闲置的 `48× H200` 自动借给低优先级（`Priority=10`）的 LoRA 微调、合成数据生成与大批量离线评测任务（配合异步 Checkpoint 优雅驱逐），直接省去单独采购 `64× H200` 训练孤岛集群的 **`$4.61M`** 预算！

### 灵魂拷问 2：硬件 `MIG` vs. `CUDA MPS` vs. 软件 `HAMi / vCUDA`，切卡方案怎么选才不会炸生产？
- **三大切卡技术红线对比**：
  1. **硬件 `MIG`（Multi-Instance GPU，如 `H200 1g.18gb` / `2g.35gb`）—— 多租户生产首选**：在芯片物理层将 SM 计算单元、HBM 显存通道、L2 Cache 与 Crossbar 彻底硬隔离；一个切片发生 CUDA Xid 错误或显存打满，对同卡其他 6 个切片的影响为 **`0.0%`**。用 **`4× H200` 开启 `1g.18gb`（共 `28` 个 `18GB` 硬件实例）**即可完美承载企业全部 `28` 个 Embedding / Reranker / OCR / 语音小模型，替代原本浪费的 `16× H200` 整卡！
  2. **`CUDA MPS`（Multi-Process Service）—— 同租户同进程组加速首选**：共享单一硬件 GPU Context，允许同一业务内部比如“主模型 + Draft 投机小模型”并发打满 SM，但**无故障隔离（单进程崩则全崩）**，严禁跨部门混部；
  3. **`HAMi / vCUDA`（`LD_PRELOAD` API 拦截配额）—— 仅限研发测试 Notebook 环境**：支持按 `1%` 算力或任意 MB 显存软切片、甚至支持显存超卖，极适合百名算法工程师共用开发机写 Jupyter Notebook；但因其本质是用户态拦截且共享底层 Context，**绝对禁止用于高 SLA 生产推理**！

---

## 三、生产落地 Checklist

- [ ] **集群调度器**：企业混合训推集群统一收敛至 **`Kubernetes + Kueue (TAS) / Volcano / NVIDIA KAI`**，配置日间在线推理（高优）与夜间微调/Batch（低优可抢占）的 **`Cohort` 潮汐借用策略**；
- [ ] **网络与设备亲和**：启用 **`K8s DRA (Dynamic Resource Allocation)` + `Kueue Topology-Aware Scheduling`**，强制 `TP=8` 绑定单节点 `NVSwitch`、`EP=16` 绑定单台 `Leaf` 交换机，并自动对齐 GPU 与 `mlx5` RDMA 网卡 NUMA 亲和；
- [ ] **分层切卡治理**：生产环境辅助小模型强制使用 **`Hardware MIG (1g.18gb / 2g.35gb)`**；研发 Notebook 环境使用 **`HAMi` 软切片**。
