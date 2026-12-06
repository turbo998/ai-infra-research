# 企业级智算集群调度与单卡切分选型及容量算卡指南：`裸金属 Slurm` vs. `Kubernetes + Kueue TAS 拓扑成组调度 + DRA` × `硬件 MIG` vs. `CUDA MPS` vs. `Time-Slicing`（#793）

> **Language / 语言**: **简体中文** | [English](./enterprise-k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-sizer-faq.en.md) · [📱 打开交互式 H5 精读与集群潮汐/MIG算卡沙盘](../h5/k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-lab.html) · [🧮 打开独立交互计算器 (Sizer)](../reports/enterprise-k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-sizer.html) · [🃏 查看 7-Card 4:5 评测报告](../reports/enterprise-k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_k8s_kueue_tas_slurm_mig_mps_gpu_sharing_scheduler_sizer/README.md) · [返回总目录](../full-catalog-zh.md)

![企业级智算集群调度 Slurm vs K8s Kueue TAS 与 MIG/MPS/Time-Slicing 切分算卡总览](../../assets/svg/enterprise-k8s-kueue-tas-slurm-mig-mps-gpu-sharing-scheduler-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速览）

| 评估维度 | 方案 A：训练/推理物理拆池 (`Slurm 训练池 96卡` + `K8s 推理池 192卡` · 小模型独占整卡) | 方案 B：原生 K8s 默认调度 (`kube-scheduler` 盲排 + `Time-Slicing` 时间片共享) | 方案 C：K8s + `CUDA MPS` 共享 + 普通 `PodGroup`（无机架/叶交换机拓扑感知） | 方案 D：**K8s + `Kueue TAS`（拓扑感知成组调度 + 昼夜潮汐抢占）+ `DRA 硬件 MIG`** ✅ |
|---|---|---|---|---|
| **目标企业共池负载（可调基准）** | 白天：`160× H200` 大模型 PD 推理 + `30` 个小模型微服务（Embedding/Reranker/OCR/Guardrail）；夜间：`96× H200` GRPO/SFT 后训练 | 同左（试图共池，但缺乏硬件级显存隔离与叶交换机亲和调度） | 同左（采用 `CUDA MPS` 共享 SM，但单容器崩溃会连带杀死同卡全部进程） | 同左（白班保推理 SLA，夜班 `21:00–07:00` 潮汐回收空闲推理卡跑训练，小模型走硬件 MIG） |
| **`30` 个小模型微服务占用整卡数** | **`32× H200`**（每个 `4GB` BGE/Reranker 独占 `141GB H200`，显存利用率仅 **`11.4%`**） | **`8× H200`**（`Time-Slicing` 频繁上下文切换导致 `P99` 抖动飙至 **`68.0ms`** 且相互 OOM） | **`6× H200`**（`P99 = 9.5ms`，但 **故障爆炸半径 `100%`**：任一租户 CUDA Fault 团灭整卡） | **`6× H200`（开启 `7× 1g.18gb` / `3× 2g.35gb` 硬件 MIG：立省 `26` 张卡 / `-81.2%`）** |
| **小模型尾延迟 (`P99`) 与故障隔离** | `8.2 ms` / 整卡物理隔离（极度浪费） | `68.0 ms` ❌（上下文切换抖动 `8.1×`）/ **零显存与故障隔离** ❌ | `9.5 ms` / **共享 CUDA Context，零硬件故障隔离** ❌ | **`8.4 ms` ✅ / 独立显存控制器+L2+SM 硬件强隔离（爆炸半径 `0%`）** ✅ |
| **多机训练/MoE 跨叶交换机有效 MFU** | `91.2%`（Slurm `topology/tree` 锁定同叶交换机） | **`56.0%`** ❌（`kube-scheduler` 将 Pod 随机打散跨 Spine，触发 RoCE 拥塞） | **`62.5%`** ❌（虽有成组启动，但无 Leaf/Rail 拓扑亲和） | **`91.5%` ✅（`Kueue TAS` 强制优先分配同一 NVLink 域与同一 Leaf 交换机）** |
| **全集群 24 小时平均真实 GPU 利用率** | **`44.2%`**（推理池夜间空转 `65%`，训练池白天排队或闲置） | `58.0%`（碎片化严重） | `64.5%` | **`88.6%` ✅（夜间自动将 `96–112` 张闲置推理卡通过优雅抢占借给训练）** |
| **所需采购/租赁总卡数与 3 年 TCO** | **`288× H200`**（`192` 推理 + `96` 训练独立池 · **`$2,268.0万`**） | **`240× H200`**（**`$1,890.0万`**） | **`224× H200`**（**`$1,764.0万`**） | **`168× H200`（`160` 大模型 + `6` MIG 小模型 + `2` 热备，夜间零增购跑完 `96` 卡训练 · `$1,323.0万`）** |
| **3 年净省金额与架构师选型铁律** | 基线（物理割裂导致双倍买卡） | 严禁在多租户生产使用 `Time-Slicing` | `MPS` 仅限同一可信请求内部的投机/并行分支 | **3 年净省 `$945.0万 (-41.7%，少买 120 张 H200)`** |

---

## 2. 灵魂拷问 Q&A：为什么把训练和推理塞进同一个 Kubernetes 集群后，白天推理抖动、晚上训练掉速 38%？（Real-World Pain Points）

### Q1：企业里有几十个 `1B–8B` 的 Embedding、Reranker、OCR、语音与安全护栏小模型，单卡切分到底该选 `Time-Slicing`、`CUDA MPS` 还是 `硬件 MIG`？
在企业 RAG 与 Agent 平台中，除了旗舰 `70B/671B` 大模型外，往往伴随 **`30+` 个高频辅助小模型**（如 `BGE-M3`、`bge-reranker-v2-m3`、`PaddleOCR`、`Llama-Guard-3-8B`、`Whisper-large-v3`），单个模型权重仅 `1.5 GB – 12 GB`。如果按传统 K8s `nvidia.com/gpu: 1` 整卡分配，**`32` 张 `$30,000+` 的 `141GB H200` 显存利用率只有可怜的 `11.4%`**！三种切分机制的底层物理差异如下：

| 切分机制 | 硬件隔离层级（SM / 显存带宽 / 地址空间） | `P99` 尾延迟表现（`30` 微服务压测） | 故障爆炸半径（OOM / Xid / 非法访存） | 架构师准入红线 |
|---|---|---|---|---|
| **1. `Time-Slicing`（时间片轮转）** | **零硬件隔离**：所有进程轮流抢占整张卡的 SM，每次毫秒级时间片切换需挂起/恢复完整 GPU 上下文，显存先到先得 | **`68.0 ms` ❌（慢 `8.1×`）**：高并发下时间片排队与 Cache 冲刷导致严重毛刺 | **100% 团灭**：任一容器多分配 1GB 显存即把同卡其余 6 个正常服务全部 OOM 挤死 | **仅限研发测试 / Notebook 闲时复用，严禁上生产在线服务** |
| **2. `CUDA MPS`（多进程服务）** | **计算空分复用、显存控制器共享**：多个进程通过统一 `MPS Server` 同时在空闲 SM 上发射 Kernel（免时间片切换），但共享同一虚拟地址空间与 HBM 内存带宽通道 | **`9.5 ms` ⚠️**：无上下文切换开销，但若某一进程跑带宽密集型算子会抢占同卡 HBM 带宽 | **100% 团灭（Fatal Fault Propagation）**：任一客户端触发非法内存访问（Segfault）或未捕获 CUDA 异常，**同卡所有 MPS 进程瞬间全部崩溃退出** | **仅限“同一业务、同一信任域”内部的多进程协同（如 RLHF 同卡 Actor+Critic），严禁跨租户/跨部门混部** |
| **3. 硬件 `MIG`（Multi-Instance GPU + K8s `DRA`）** ✅ | **全栈硅片级硬隔离**：从 **SM 计算单元、HBM 显存容量、显存控制器通道（Memory Crossbar）到 L2 Cache** 在物理硬件层面彻底切开（如 H200 支持切分为 `7× 1g.18gb` 或 `3× 2g.35gb + 1× 1g.18gb`） | **`8.4 ms` ✅（与独占整卡 `8.2ms` 几乎一致）**：物理隔离 HBM 带宽通道，邻居满载也零干扰 | **`0%` 跨实例传染**：每个 MIG 实例拥有独立硬件错误隔离域与独立 QoS，隔壁实例 OOM 或崩溃对本实例完全透明 | **企业多租户小模型（Embedding/Reranker/OCR/Guardrail）合设的唯一生产标准** |

- **算卡收益**：将 `30` 个小模型微服务通过 **K8s Dynamic Resource Allocation (`DRA`)** 编排到 **`6` 张开启硬件 `MIG` 的 H200** 上（`4` 张切为 `7× 1g.18gb` = `28` 个实例承载 Embedding/Reranker/OCR，`2` 张切为 `3× 2g.35gb` = `6` 个实例承载 `8B Guardrail`），直接释放出 **`26` 张 H200（节省 `-81.2%`，3 年净省 `$204.8万`）**，且 `P99` 稳定在 `8.4ms`！

### Q2：为什么原生 Kubernetes 跑多机分布式训练或 MoE 推理会比裸金属 `Slurm` 慢 `38%`，如何通过 `Kueue TAS`（Topology-Aware Scheduling）彻底填平差距？
1. **原生 `kube-scheduler` 的两大原罪**：
   - **原罪 ①（逐 Pod 调度死锁 Resource Deadlock）**：一个 16 节点（`128× H200`）训练任务若同时提交两个，A 任务抢到 70 张卡、B 任务抢到 58 张卡，双方都凑不齐 128 张卡而永久死锁挂起；
   - **原罪 ②（拓扑盲排跨 Spine 拥塞）**：`kube-scheduler` 只看哪台服务器有空闲 GPU，把同一个多机 `AllReduce / All-to-All` 任务的 16 台节点随机撒在 4 个不同的机柜/Leaf 交换机下，迫使原本应在单台 Leaf 交换机内部闭环的 RDMA 流量全部跨 Spine 级联碰撞，有效训练算力利用率（`MFU`）从 `91.2%` 暴跌至 **`56.0%`（损失 `-38.6%`）**！
2. **`Kueue + Topology-Aware Scheduling (TAS) + 昼夜潮汐抢占` 的破局之道**：
   - **三级拓扑域强亲和（`Block / Rack / Node`）**：在 `Kueue` 中声明 `topology.kueue.x-k8s.io/rack` 与 `leaf-switch` 层级，强制 `Gang Scheduling`（要么一次性在同一个 Leaf 交换机下凑齐全部 `N` 台节点，要么在队列中等待），使 K8s 上的多机训练 MFU 恢复至 **`91.5%`（与裸金属 Slurm 完全持平）**；
   - **昼夜潮汐算力借用（Diurnal Tidal Preemption）**：白天（`08:00–21:00`）高优先级 `Priority=100` 的在线 PD 分离推理池吃满 `160× H200`；夜间（`21:00–07:00`）在线流量回落 `70%`，HPA/KEDA 自动缩容推理副本并释放出 **`96–112× H200`**，`Kueue` 立即将其成组调度给低优先级 `Priority=10` 的夜间 `GRPO / SFT / 全量评测` 队列；次日早高峰 `07:45` 推理扩容时，`Kueue` 向训练任务发送 `SIGTERM` 触发 **异步内存 Checkpoint（`3.1s` 落盘，`#788`）** 后优雅归还 GPU——**无需单独再买 `96` 张训练卡（直接省下 `$756.0万`），全集群 24 小时真实利用率从 `44.2%` 飙升至 `88.6%`**！

---

## 3. 企业训推一体共池与硬件 MIG 动态分配参考架构图（Reference Architecture）

```mermaid
flowchart TD
    subgraph Workloads["1. 企业全天候混合负载 (白天重推理 · 夜间重训练 · 30+ 小模型常驻)"]
        W1["P0: 大模型在线 PD 推理 (70B/671B)<br/>早高峰需 160x H200 · 夜间仅需 48x H200"]
        W2["P0: 30 个小模型微服务<br/>(Embedding / Reranker / OCR / Guardrail)"]
        W3["P2: 夜间 GRPO 强化学习与 SFT 训练<br/>需 96x H200 连续同轨 RDMA 算力"]
    end

    subgraph Scheduler["2. Kubernetes + Kueue TAS (拓扑成组调度) + DRA 动态资源分配控制面"]
        S1["Kueue Gang Admission & Priority Preemption<br/>(07:45 触发 3.1s 异步 Checkpoint 优雅退还推理卡)"]
        S2["TAS 三级拓扑树亲和 (NVLink 域 -> 同 Leaf 交换机 -> 同 Pod)<br/>消除跨 Spine 碎片，保障 91.5% 训练 MFU"]
        S3["K8s DRA + NVIDIA GPU Operator 动态 MIG 重构器"]
    end

    subgraph Cluster["3. 统一 168x H200 共池物理底座 (替代原 288x H200 独立双池 · 省 120 张卡)"]
        direction LR
        PoolA["核心主力池 (48x H200 · 6 节点)<br/>全天候常驻大模型 Prefill/Decode"]
        PoolB["潮汐弹性池 (112x H200 · 14 节点)<br/>白天 08:00-21:00: 扩容在线推理<br/>夜间 21:00-07:00: 100% 切给 96卡 GRPO 训练"]
        PoolC["DRA 硬件 MIG 小模型池 (6x H200 + 2 热备)<br/>4卡切 28x (1g.18gb) + 2卡切 6x (2g.35gb)<br/>0% 跨租户爆炸半径 · P99 8.4ms · 省 26 张卡"]
    end

    W1 --> S1 --> PoolA & PoolB
    W3 --> S1 & S2 --> PoolB
    W2 --> S3 --> PoolC

    style Scheduler fill:#eff6ff,stroke:#2563eb,stroke-width:2px
    style PoolB fill:#ecfdf5,stroke:#059669,stroke-width:2px
    style PoolC fill:#fef3c7,stroke:#d97706,stroke-width:2px
```

---

## 4. 四种集群编排与 GPU 切分架构定量选型决策矩阵（Decision Matrix）

| 评估维度 | 方案 A：Slurm 训练池 + K8s 推理池物理分池 | 方案 B：K8s 默认调度 + `Time-Slicing` | 方案 C：K8s 普通成组 + `CUDA MPS` | 方案 D：**K8s `Kueue TAS` 潮汐共池 + `DRA 硬件 MIG`** ✅ |
|---|---|---|---|---|
| **`30` 个小模型占卡与显存利用率** | `32× H200`（显存利用率 `11.4%`） | `8× H200`（无显存边界，频发 OOM） | `6× H200`（`78.5%`） | **`6× H200`（`82.4%` 利用率，省 `26` 张卡）** |
| **小模型 `P99` 延迟与故障爆炸半径** | `8.2 ms` / `0%`（整卡隔离） | `68.0 ms` ❌ / **`100%` OOM 传染** ❌ | `9.5 ms` / **`100%` Xid/Segfault 团灭** ❌ | **`8.4 ms` ✅ / `0%` 硅片级独立通道强隔离** ✅ |
| **96 卡分布式训练有效 MFU** | `91.2%`（Slurm Tree 拓扑） | `56.0%` ❌（跨 Spine 随机打散） | `62.5%` ❌（无 Leaf 亲和） | **`91.5%` ✅（`Kueue TAS` 同 Leaf 锁定）** |
| **全天 24h 集群综合 GPU 利用率** | `44.2%`（双池各自闲置） | `58.0%` | `64.5%` | **`88.6%` ✅（昼夜潮汐削峰填谷）** |
| **总采购/租赁卡数与 3 年 TCO** | `288× H200`（`$2,268.0万`） | `240× H200`（`$1,890.0万`） | `224× H200`（`$1,764.0万`） | **`168× H200`（`$1,323.0万` · 3 年净省 `$945.0万 / -41.7%`）** |

---

## 5. 生产落地核对清单（Pre-Production Solution Architect Checklist）

- [ ] **1. 多租户小模型强制开启硬件 `MIG`（禁用 `Time-Slicing` 与跨租户 `MPS`）**：凡显存需求 `< 16 GB` 的 Embedding/Reranker/OCR 服务统一切入 `1g.18gb`（H200）或 `1g.10gb`（H100），`< 32 GB` 的 `7B/8B` 护栏模型切入 `2g.35gb`。
- [ ] **2. 为所有 `≥2` 节点的训练与 MoE 推理作业配置 `Kueue Topology-Aware Scheduling (TAS)`**：给每台宿主机打上 `topology.kueue.x-k8s.io/leaf-switch` 与 `rack` 标签，设置 `required` 级同轨/同叶交换机成组约束，防止跨 Spine 带宽退化。
- [ ] **3. 打通“潮汐抢占信号 (`SIGTERM`) ➔ 3.1 秒异步内存 Checkpoint (`#788`)”闭环**：确保夜间借用推理卡的训练作业在早高峰 `07:45` 收到抢占通知后，能在 `15` 秒优雅退出窗口内完成 Host Pinned DRAM 快照保存，实现 **`0%` 训练进度丢失**。
