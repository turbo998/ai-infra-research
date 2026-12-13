# 企业级智算集群调度（`Kubernetes Kueue TAS + DRA + Volcano` vs. `Slurm / Slinky`）与 GPU 虚拟化切卡（`NVIDIA MIG` vs. `MPS` vs. `HAMi`）潮汐复用选型指南（`#951`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-faq.en.md`)](enterprise-k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#566`)**: **[打开 K8s Kueue 训推潮汐借卡、MIG/MPS/HAMi 切卡隔离对比与容量计算 H5 沙盘](../h5/k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-sizer.html](../reports/enterprise-k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-cards.html](../reports/enterprise-k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [集群编排基础 (`#859`)](enterprise-gpu-cluster-orchestration-slurm-vs-k8s-kueue-volcano-mig-hami-sizer-faq.md) · [Slurm vs K8s Kueue](ai-cluster-slurm-vs-kubernetes-kueue-dra-gang-scheduling-selection-faq.md)

![Enterprise GPU Orchestration & MIG/MPS/HAMi Sharing Sizer Summary](../../assets/svg/enterprise-k8s-kueue-dra-slurm-mig-mps-hami-sharing-951-faq-summary.svg)

---

## 📌 一、一页纸核心结论速览（Executive Summary）

企业在建设百卡至千卡智算中心时，必然面临两大核心底座选型：**① 集群调度器到底选科研界传统的裸金属 `Slurm`，还是云原生的 `Kubernetes (Kueue + DRA + Volcano / KAI)`？② 公司内部有 `28` 个轻量小模型（Embedding 向量化、Cross-Encoder 重排、OCR、语音 VAD、`7B` 分类器），每个模型只占 `4~14 GB` 显存，如果给每个小模型分配一整张 `141 GB H200`，`28` 张卡的显存利用率只有 `11%`！到底该用硬件 `MIG`、驱动级 `MPS` 还是开源 `HAMi / 时间片` 来切卡？**

1. **小模型切卡铁律：跨部门生产环境必选硬件 `NVIDIA MIG (1g.18gb / 2g.35gb)`（`0.0%` 故障爆炸半径，`28` 张卡直接缩至 `4` 张 H200！）**：
   - **为什么严禁在多租户生产环境用 `CUDA MPS` 或 `Time-Slicing`？** 因为 `MPS` 共享同一个 GPU 硬件上下文与错误域——只要卡上 7 个租户里的**任何 1 个小模型触发 `CUDA OOM` 或 `Xid 31` 内存越界，整张 GPU 上的全部 7 个生产服务会瞬间同时崩溃重启（`100%` 故障传染）**！
   - **硬件 `MIG (Multi-Instance GPU)`**：将 1 张 `H200 (141 GB)` 在物理芯片级切分为 **7 个完全独立的 `1g.18gb` 硬件实例**（各自拥有独立的 SM 计算单元、独立的 HBM3e 显存通道、独立的 L2 Cache 与独立的硬件错误隔离域），**仅用 `4× H200`（`4 × 7 = 28` 个 MIG 实例）即可 100% 物理隔离承载原本独占 `28` 张卡的小模型，净省 `24× H200 ($1.73M)`**！
2. **训推一体共池铁律：告别“Slurm 训练群 + K8s 推理群”两套物理烟囱，统一收敛至 `Kubernetes + Kueue TAS (拓扑感知成组调度) + DRA`（再省 `52× H200 = $3.74M`）**：
   - 过去训练团队建一套 `52` 卡 Slurm 集群（白天有时闲置），推理团队建一套 `64` 卡 K8s 集群（夜间 `22:00–07:00` 闲置 `75%`），加上 `28` 卡小模型共买 **`144× H200 ($10.37M)`**；
   - 统一收敛至 **`Kubernetes + Kueue Cohort`**：白天 `64` 张大卡保障在线推理 SLA，一到夜间 `22:00` 在线流量回落，`Kueue` 自动将空闲的 **`48` 张 H200 借给低优先级可抢占（Preemptible）的训练/微调队列**；若白班也需跑小规模固定训练则仅保留 `16` 张加上借用机制，使全群从 `144× H200 ($10.37M)` 压至 **`68× H200 ($4.90M，24h 利用率从 `38.5%` 跃升至 `86.4%`，3 年净省 `$5.47M / -52.8%`)`**！

| 评估指标（`28` 个小模型 + `64` 卡在线推理 + 每日微调训练） | ⛔ 物理烟囱：28卡整卡小模型 + 64卡 K8s + 52卡独立 Slurm | ⚠️ 软切卡共池：`CUDA MPS / 时间片`（无硬件故障隔离） | ✅ 统一 `K8s + Kueue TAS/Cohort` + `4×H200 硬件 MIG`（`68× H200`） | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **28 个小模型占用的 H200 物理卡数** | `28× H200`（每卡仅用 `14GB`，浪费 `90%`） | `4× H200`（但存在严重抖动与崩溃传染） | **`4× H200`（切分为 `28 × 1g.18gb` 硬件 MIG 实例）** | **小模型硬件直省 `-85.7%`（省 `24` 卡）** |
| **邻卡 OOM / Xid 故障传染率（Blast Radius）** | `0.0%` | **`100.0%`（1 个容器越界整卡 7 个服务全崩）** | **`0.0%`（硬件显存控制器与交叉开关物理隔离）** | **达到金融级多租户 SLA** |
| **24 小时全集群算力有效利用率** | `38.5%`（训推两套集群无法跨界借卡） | `72.0%` | **`86.4%`（`Kueue Cohort` 夜间自动借用 `48` 张推理卡跑微调）** | **算力利用率提升 `2.24×`** |
| **集群 GPU 总规模与 3 年总 TCO** | `144× H200`（**`$10.37M`**） | `84× H200`（`$6.05M`） | **`68× H200`（`$4.90M`）** | **3 年净省 `$5.47M (-52.8%)`** |

---

## ⚖️ 二、四大 GPU 切卡共享技术与三大集群调度器横向选型矩阵（Decision Matrix）

### 2.1 四大 GPU 共享/切卡技术选型表

| 切卡技术 | 显存隔离级别 | 算力 (SM) 与带宽隔离 | 故障隔离（他山之错是否死机） | 最大切分数 (`H100/H200`) | 架构师首选适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **✅ `NVIDIA MIG` (硬件多实例)** | **⭐⭐⭐⭐⭐ 物理级硬隔离** | **⭐⭐⭐⭐⭐ 独立显存通道 & SM** | **⭐⭐⭐⭐⭐ `0%` 传染（独立硬件域）** | **7 个 (`1g.18gb`)** 或 4/2 个 | **多部门生产小模型（Embedding/Rerank/OCR/7B）唯一推荐标准** |
| **`CUDA MPS` (多进程服务)** | ⭐⭐ 软限制 | ⭐⭐⭐ 百分比上限 | **⛔ 无隔离（1 进程 Xid 整卡崩）** | 48 个客户端进程 | **同一业务内部**（如单租户 RLHF Actor+Critic 同卡紧耦合加速） |
| **`HAMi / vGPU 拦截层`** | ⭐⭐⭐⭐ API 驱动拦截限制 | ⭐⭐⭐ 时间片配额 | ⭐⭐⭐（部分运行时错误可隔绝） | 任意百分比（如 `10%`） | **算法工程师 Jupyter / VS Code 交互式开发调试工作站（`#884`）** |
| **`K8s Time-Slicing` (原生时间片)** | ⛔ **0 显存隔离（极易 OOM）** | ⭐ 轮流上下文切换 | ⛔ 无隔离 | 任意 | **仅限非生产 CI 单测**，生产环境严禁使用 |

### 2.2 `Slurm` vs. `Kubernetes + Kueue TAS + DRA` vs. `Slinky (Slurm on K8s)` 选型表

| 评估维度 | **裸金属 `Slurm`** | **`Kubernetes + Kueue TAS + DRA + Volcano`** | **`Slinky` (`Slurm-on-K8s` 融合桥接)** |
| :--- | :--- | :--- | :--- |
| **核心优势** | 千卡 MPI 同步作业极速拉起、HPC 研究员最熟悉 | **训推一体共池、微服务网关（Envoy GIE）与潮汐抢占统一控制面** | 保留研究员 `sbatch` 习惯，底层由 K8s 统一管卡 |
| **拓扑感知成组调度（Gang + Rail/NVLink）** | ⭐⭐⭐⭐⭐ 原生 topology.conf | **⭐⭐⭐⭐⭐（`Kueue TAS` 按机柜/节点/Rail 层级成组分配）** | ⭐⭐⭐⭐ |
| **架构师首选生产定位** | **100% 纯预训练科研超算中心（无在线推理任务）** | **企业级训推一体 AI 平台首选标准底座** | 存量拥有大量 Slurm 脚本需平滑迁入 K8s 的过渡团队 |

---

## 🏗️ 三、统一 K8s + Kueue TAS 训推潮汐共池与 4×H200 硬件 MIG 参考架构（Reference Architecture）

```mermaid
flowchart TB
    Control["统一控制面: Kubernetes + Kueue (Cohort & Topology-Aware Scheduling) + K8s DRA"]

    Control -->|"分区 ①: 4× H200 硬件 MIG 池 (切为 28 × 1g.18gb)"| MIG["承载 28 个部门生产小模型 (BGE Embedding / Reranker / OCR / 7B)<br/>硬件显存通道与 SM 物理隔离 · 0.0% 故障传染 · 省下 24 张整卡!"]

    Control -->|"分区 ②: 64× H200 主力大卡池 (日间 P0 高优在线推理)"| MainPool["日间 08:00-22:00: 100% 保障 vLLM V1 / SGLang 在线大模型 SLA<br/>夜间 22:00-07:00: Kueue Cohort 自动将 48 张闲卡借给低优微调/蒸馏作业!"]

    MainPool ==>|"早高峰 08:00 流量回升前: 优雅 Checkpoint 抢占归还"| Preempt["两阶段异步保存 Checkpoint (3.1s) ➔ 毫秒级归还在线推理池<br/>全集群从 144×H200 ($10.37M) 压至 68×H200 ($4.90M，净省 $5.47M!)"]
```

---

## ✅ 四、上线前核对清单（Pre-Production Checklist）

- [ ] **全面盘点集群内所有显存占用 `< 18 GB` 或 `< 35 GB` 的独立小模型 Pod**，统一迁入开启 `1g.18gb / 2g.35gb` 的 `H200 MIG` 节点池，严禁小模型霸占整张 141GB H200；
- [ ] **禁止在不同业务部门的生产服务之间使用 `CUDA MPS` 或 `Time-Slicing` 共卡**，避免单租户代码 Bug 引发整卡级联崩溃；
- [ ] **在 K8s 训推共池集群启用 `Kueue Topology-Aware Scheduling (TAS)`**，声明 `kueue.x-k8s.io/podset-required-topology: rack/node`，确保多卡分布式任务优先分配在同一台 8 卡 NVLink 节点或同一组 Leaf 交换机下。
