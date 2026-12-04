# 企业级 Kubernetes 智算集群弹性伸缩与亚秒级/秒级冷启动（`K8s GPU Autoscaling & Fast Cold Start`）选型指南：`传统 HPA + 420s 镜像拉取` vs. `KEDA 队列/KV 指标 + 4.8s RDMA P2P 权重广播 + 0.75s DDR5 休眠唤醒`容量手算（`#764`）

> **Language / 语言**: **简体中文** | [English](./enterprise-k8s-gpu-autoscaling-keda-rdma-coldstart-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/k8s-gpu-autoscaling-keda-rdma-coldstart-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-k8s-gpu-autoscaling-keda-rdma-coldstart-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-k8s-gpu-autoscaling-keda-rdma-coldstart-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_k8s_gpu_autoscaling_keda_rdma_coldstart_sizer/run.py)

![Enterprise K8s GPU Autoscaling KEDA & Sub-6s RDMA Cold-Start Sizer Summary](../../assets/svg/enterprise-k8s-gpu-autoscaling-keda-rdma-coldstart-sizer-faq-summary.svg)

---

## 📌 一、3 分钟核心结论卡片（Executive Summary for Cloud & AI Solution Architects）

在企业自建 Kubernetes / AKS 智算集群承载具有显著早晚波峰与突发流量的生产业务（峰值 `350 QPS`，昼夜峰谷比 `3.4×`，突发流量爬坡速率 `+5 QPS/s`）时，为什么绝大多数运维团队**根本不敢在低谷期缩容释放 GPU，被迫 24 小时按 `100%` 峰值死守 `64× H200`（白交 `37.5%` 的闲置算力税）**？

1. **传统 K8s GPU 弹性扩容彻底失效的两大工程真凶**：
   - **真凶 ①（指标选错：用 `HPA` 监控 `DCGM_FI_DEV_GPU_UTIL`）**：`GPU_UTIL` 只代表“过去采样周期内至少有 1 个 SM 内核在执行”。在显存带宽受限的大模型 Decode 阶段，哪怕单卡只跑 `B=2` 个并发请求，`GPU_UTIL` 也会显示 **`96%–99%`**；等到 `B=64` 显存打满、请求大面积排队超时，它依然是 `99%`！因此 `GPU_UTIL` 对大模型负载完全失明。
   - **真凶 ②（启动太慢：`420 秒 = 7 分钟` 容器冷启动）**：把 `140 GB` 模型权重打包进巨型容器镜像，扩容时经历“拉取解压镜像 `210 s` + 从共享 NFS 读取 Safetensors `165 s` + 重跑 `torch.compile / CUDA Graph` 捕获 `45 s`”——等 `7 分钟` 后新 Pod 终于 Ready，营销活动突发流量早已因连环 `HTTP 429` 彻底崩溃！
2. **破局黄金架构：`KEDA` 双业务水位触发（`KV Cache % + Waiting Queue`）+ 引擎镜像与权重解耦 + `400G RDMA P2P` 跨节点内存权重广播（`4.8 s` 冷启动）+ `vLLM Sleep Level-1` 本机 `DDR5` 休眠唤醒（`0.75 s` 热唤醒）！**
   - **指标纠偏**：用 `KEDA` 直接采集 `vLLM / SGLang` 暴露的 **`kv_cache_usage_perc > 75%`** 与 **`num_requests_waiting > 4`**（或 `DCGM_FI_PROF_DRAM_ACTIVE` 真实 HBM 带宽利用率）；
   - **跨机全新扩容（`420 s → 5.5 s`，提速 `76.4×`）**：基础引擎镜像瘦身至 `3.5 GB`（节点预热）并挂载持久化 `CUDA Graph` 编译缓存；新 Pod 启动后不读慢速对象存储，而是通过 **`400G GPUDirect RDMA`（`48 GB/s`）直接从同集群正在运行的存活副本 HBM 内存中 P2P 广播复制 `144 GB` 权重（仅需 `3.0 s` 传输 + `2.5 s` 初始化 = `5.5 s` Ready！）**；
   - **同机潮汐复用（`0.75 s` 亚秒级唤醒）**：夜间低谷将 `24` 张空闲推理卡通过 `Sleep Mode` 把权重换出至本机 `Host Pinned DDR5`（耗时 `0.6 s`），腾出 HBM 跑夜间后训练/批处理；早高峰来临瞬间经 `PCIe Gen5` 在 **`0.75 s`** 内满血恢复在线服务！
   - **端到端收益**：将在线独占等效卡数从死守峰值的 `64× H200` 压降至 **`40× H200`（释放 `24` 张卡创收，等效省卡 `-37.5%`）**，突发流量下 `HTTP 429` 丢包率从 `18.4%` 降至 **`0.0%`**，3 年净省 **`$1,565,856`**！

```mermaid
flowchart LR
    Burst["早高峰 / 突发流量爬坡 (+5 QPS/s)\n(峰值 350 QPS · 昼夜峰谷比 3.4x)"] --> KEDA["KEDA 精准扩容控制器\n监控 kv_cache_usage > 75% 或 waiting_queue > 4\n(摒弃失真的 GPU_UTIL!)"]
    KEDA -->|"优先唤醒同机潮汐休眠卡 (0.75s!)"| Sleep["路径 A: vLLM Sleep Level-1 唤醒\n从本机 Host Pinned DDR5 (900GB/s) 零拷贝恢复权重\n0.75 秒即刻接管流量!"]
    KEDA -->|"跨节点冷扩容 (5.5s!)"| RDMA["路径 B: 400G RDMA P2P 内存权重广播\n3.5GB 预热引擎镜像 + 持久化 CUDA Graph 缓存\n从邻近存活 Pod HBM 经 48GB/s RDMA 3.0s 拷完 144GB 权重!"]
    Sleep & RDMA --> Out["冷启动从 420s 压至 0.75s–5.5s (提速 76x–560x)\n免除 24 张静态空转备卡 · 3年净省 $156.6万 · 0.0% 突发丢包"]
```

---

## 🔍 二、架构师灵魂拷问 Q&A（冷启动时间与静态冗余备卡手算公式）

### Q1：如何用数学公式证明“容器冷启动时间 $T_{\text{cold\_start}}$ 越长，集群被迫常年空转的静态冗余备卡数 $N_{\text{buffer}}$ 就越多”？

设业务流量突发爬坡速率为 $\alpha_{\text{surge}}$（例如每秒新增 $\alpha_{\text{surge}} = 5\text{ QPS/s}$），单张 `H200` 可稳态承载 $q_{\text{gpu}} = 8.0\text{ QPS}$。从 `KEDA` 检测到水位触线发出扩容指令，到新 Pod 真正加载完权重接管流量，中间存在一段空白窗口 $T_{\text{cold\_start}}$：
- 为了在这段 $T_{\text{cold\_start}}$ 窗口内不触发 `HTTP 429` 雪崩，集群必须**常年提前多开一批空转的热备缓冲卡 $N_{\text{buffer}}$** 来硬扛这段时间累积的突发流量：
  $$N_{\text{buffer}} = \left\lceil \frac{\alpha_{\text{surge}} \times \min\left(T_{\text{cold\_start}},\ T_{\text{surge\_duration}}\right)}{q_{\text{gpu}}} \right\rceil$$
- **当传统冷启动耗时 $T_{\text{cold\_start}} = 420\text{ s}$（远大于突发爬坡全过程 `38 s`）时**：扩容完全来不及救火，运维被迫 24 小时常驻 **`24 张 H200` 静态冗余卡（3 年白烧 `$156.6万`）**；
- **当开启 `RDMA P2P 广播 (5.5 s)` + `DDR5 Sleep 唤醒 (0.75 s)` 时**：新卡在突发刚开始的第 `0.75–5.5 秒` 内就已满血并网接管流量，所需常驻空转缓冲卡骤降至 **`≤ 2 张`（削减 `-91.7%` 静态备卡浪费）**！

---

### Q2：`420 秒` 传统容器冷启动的每一秒都花在了哪里？架构师如何逐项砍到 `5.5 秒`？

| 冷启动阶段拆解 (`144 GB` 权重模型) | 传统巨型镜像 + NFS 方案 | `#764` 极速弹性方案（镜像解耦 + RDMA P2P + 图缓存） | 耗时压缩比 |
| :--- | :---: | :---: | :---: |
| **1. 容器镜像拉取与解压 (`Image Pull`)** | `210.0 s` *(150GB 巨型镜像)* | **`0.4 s`（镜像仅含 `3.5 GB` 引擎且 DaemonSet 预热）** | **`525.0×`** |
| **2. Python / CUDA 上下文初始化** | `12.0 s` | **`1.2 s`（预加载基础 runtime 容器池）** | `10.0×` |
| **3. `144 GB` 模型权重加载入 HBM** | `153.0 s` *(多节点争抢 NFS)* | **`3.0 s`（从存活 Pod HBM 经 `400G RDMA` `48 GB/s` P2P 广播！）** | **`51.0×`** |
| **4. `torch.compile / CUDA Graph` 捕获** | `45.0 s` *(每次现场编译)* | **`0.9 s`（挂载持久化编译缓存 `VLLM_CACHE_ROOT`）** | **`50.0×`** |
| **端到端冷启动总耗时 (`Total Ready`)** | **`420.0 s` (7 分钟 ❌)** | **`5.5 s`（同机 DDR5 Sleep 唤醒更仅需 `0.75 s` ✅）** | **`76.4× – 560×`** |

---

## 📊 三、`350 QPS` 企业 K8s 智算集群四种弹性伸缩方案 3 年 TCO 决算矩阵

| 评估维度 | 方案 1：传统 `HPA (GPU_UTIL)` +<br>`420s` 巨型镜像 (被迫常驻峰值) | 方案 2：`KEDA` 指标 + 对象存储拉取<br>(`Nydus / S5cmd` · `48s` 冷启动) | 方案 3：`KEDA` + `3FS/Lustre GDS`<br>(`14.5s` 存储直读冷启动) | 方案 4（`#764` 推荐）：`KEDA` + `4.8s RDMA P2P`<br>**+ `0.75s DDR5 Sleep` 潮汐复用 (`40× H200`)** |
| :--- | :---: | :---: | :---: | :---: |
| **新副本扩容就绪耗时 (`Cold Start`)** | `420.0 s` ❌ *(完全来不及)* | `48.0 s` ⚠️ | `14.5 s` ✅ | **`5.5 s` (跨机 RDMA) / `0.75 s` (同机 DDR5 唤醒)** |
| **突发洪峰期间 `HTTP 429` 失败率** | `18.4%` *(或被迫死守 64 卡)* | `6.2%` ❌ | `1.1%` | **`0.0%` ✅（亚秒/秒级削峰零丢包）** |
| **在线业务全天等效占用 `H200` 卡数** | `64× H200` *(24h 死守峰值)* | `52× H200` | `44× H200` | **`40× H200`（释放 `24` 张卡跑后训练 · 省 `-37.5%`）** |
| **集群 24h 有效算力利用率** | `41.2%` ❌ | `58.4%` | `76.5%` | **`91.2%` ✅（分钟级潮汐切换训推任务）** |
| **3 年在线推理分摊总成本 (`3-Yr TCO`)** | `$4,175,616` | `$3,392,688` | `$2,870,736` | **`$2,609,760`（3 年净省 `$1,565,856 / -37.5%`）** |

---

## ✅ 四、生产落地核对清单（Pre-Production Checklist）

- [ ] **立即从 K8s HPA 配置中删除 `DCGM_FI_DEV_GPU_UTIL`**：改用 `KEDA` 采集 `vllm:kv_cache_usage_perc`（阈值 `75%`）与 `vllm:num_requests_waiting`（阈值 `4`）。
- [ ] **严禁把 `.safetensors` 权重文件打包进 Docker 镜像**：保持容器镜像 `<5 GB`，通过 `VLLM_CACHE_ROOT` 持久化 `torch.compile` 与 `CUDA Graph` 缓存。
- [ ] **启用跨节点 `RDMA P2P Weight Broadcast` 与同节点 `vLLM Sleep Level-1 (Host Pinned DDR5)`**：将跨机扩容压入 `<6 秒`、同机潮汐切换压入 `<1 秒`。
