# 企业多模型 GPU 共池整合（Multi-Model Consolidation）：`NVIDIA Dynamo / vLLM V1` 亚秒级休眠唤醒（`0.65s Pinned DDR5 Sleep-Wake`）、硬件 `MIG` vs. `CUDA MPS` vs. 独立烟囱选型与容量测算指南（`#694`）

> **Language / 语言**: **简体中文** | [English](./enterprise-multimodel-gpu-consolidation-sleep-wake-mig-mps-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/multimodel-gpu-consolidation-sleep-wake-mig-mps-sizer-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-multimodel-gpu-consolidation-sleep-wake-mig-mps-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-multimodel-gpu-consolidation-sleep-wake-mig-mps-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_multimodel_gpu_consolidation_sleep_wake_mig_mps_sizer/run.py)

---

## 📌 3 分钟核心结论卡片（Executive Summary for Cloud & AI Solution Architects）

在企业 AI 平台进入规模化投产后，架构师面临的最大成本黑洞往往不是单一主模型跑不快，而是**“多部门、多专模烟囱式独占 GPU（Model Sprawl）”**：全集团上线了 **`18` 个生产模型**（`8` 个 `≤14B` 护栏/重排/视觉小模型 + `4` 个全天候高频 `70B` 主力模型 + `6` 个各业务线独立全参微调的低频/潮汐 `70B` 专模，合计峰值 `240 QPS`）。如果按传统方式为每个模型分配常驻独占 GPU 实例，整群需要 **`64× H200`（`$139.2万/年`）**，但平均 GPU 算力利用率仅有可怜的 **`18.4%`**（`81.6%` 时间在空转烧钱）！

本指南围绕 **`硬件 MIG` vs. `CUDA MPS` vs. `vLLM V1 / SGLang / Dynamo Level-1 0.65s 休眠唤醒（Sleep-Wake）`** 三大技术，给出精确手算公式与三层共池定容方案：

1. **为什么传统 Kubernetes `HPA / KEDA Scale-to-Zero` 在 `70B` 大模型上完全失效？（`145 秒` vs. `0.65 秒`，相差 `223.1×`！）**
   - **传统 K8s 缩容至零（Scale-to-Zero）的 `145 秒` 灾难**：当某个部门的 `70B` 专模闲置被销毁 Pod 后，一旦有业务请求到达，重新调度容器、初始化 PyTorch/NCCL、从共享存储加载 `72 GB` Safetensors 权重并重新捕获 CUDA Graph 需要 **`145,000 ms`（`145 秒`）**，所有前端 HTTP 请求全部超时报错。
   - **`vLLM V1 / Dynamo Level-1 Sleep-Wake` 的 `0.65 秒` 物理手算**：
     - **休眠（Sleep Level-1）**：不销毁进程、不卸载已编译的 CUDA Graph，仅调用虚拟显存解绑（`cuMemUnmap`）将 `TP=2` 单卡 **`36.0 GB` FP8 权重分片**备份驻留在宿主机 **`2,304 GB` Pinned DDR5 内存**中，GPU HBM 占用瞬间从 `36.0 GB` 降至 **`0.58 GB`（释放 `98.4%` 权重显存）**，让位给其他活跃模型。
     - **唤醒（Wakeup）**：网关收到该模型请求时，通过宿主机双路 PCIe Gen5 x16（单卡实测有效 DMA 带宽 $BW_{\text{PCIe5}} = \mathbf{56.0\text{ GB/s}}$）将 `36.0 GB` 权重直接刷回 HBM：
       $$T_{\text{wake}} = \frac{36.0\text{ GB}}{56.0\text{ GB/s}} + T_{\text{cuMemMap}} = 643\text{ ms} + 7\text{ ms} = \mathbf{650\text{ ms}\ (0.65\text{ s})}$$
     - 相比 K8s 冷启动提速 **`223.1×`**！即使算上唤醒后的首次 Prefill（`270 ms`），冷唤醒首请求 `P99 TTFT` 也仅为 **`920 ms`**，完全在交互式 SLA（`≤1,500 ms`）之内。
2. **一张表划清 `硬件 MIG`、`CUDA MPS`、`S-LoRA` 与 `Sleep-Wake` 的四大选型红线**：
   - **① `≤14B` 小模型 / Embedding / Reranker / 安全护栏** → 强制选 **`NVIDIA 硬件 MIG`（`1g.18gb / 2g.35gb / 3g.71gb`）**：100% 硬件级隔离 SM、L2 Cache 与 HBM 内存控制器，跨租户 `TPOT` 抖动为 **`0.0%`**。
   - **② 同一基座的百个部门微调模型** → 优先选 **`S-LoRA / Punica` 动态多适配器共池（见 `#676`）**。
   - **③ 不同基座 / 全参微调 / 异构架构的低频 `32B–70B` 模型（占空比 `<35%`）** → 强制选 **`Pinned DDR5 0.65s Sleep-Wake` 时分复用池**；**严禁**将两个 `70B` 模型（$2 \times 72\text{ GB} = 144\text{ GB} > 141\text{ GB}$）同时硬塞进同一组 `CUDA MPS` 卡引发雪崩 OOM！
3. **三层整合终局方案（`Scheme C`：`64 → 24× H200`，省卡 `-62.5%`，3 年净省 `$261.0万`）**：
   - 将 `18` 个模型整合为 **`4× H200 MIG 小模型池`（承载 8 个专模）+ `12× H200 常驻 PD 热池`（承载 4 个高频 70B）+ `8× H200 0.65s Sleep-Wake 弹性复用池`（承载 6 个低频 70B）= `24× H200`**。
   - 集群平均 GPU 利用率从 `18.4%` 跃升至 **`78.6%`（`4.27×`）**，常驻热请求 `P99 TTFT = 245 ms`、唤醒请求 `P99 TTFT = 920 ms`、`P99 TPOT = 13.6 ms`（`SLA Goodput = 99.5%`），3 年总 TCO 从 `$417.6万` 压降至 **`$156.6万`（净省 `$2,609,760`）**。

![企业多模型 GPU 共池整合：0.65s Pinned DDR5 休眠唤醒 vs 硬件 MIG vs CUDA MPS 架构总结图](../../assets/svg/enterprise-multimodel-gpu-consolidation-sleep-wake-mig-mps-sizer-faq-summary.svg)

---

## 🔍 架构师灵魂拷问（Core Architecture Q&A）

### Q1：很多团队尝试用 `CUDA MPS` 在同一台 `8× H200` 上同时跑多个业务部门的大模型，为什么上线后频繁出现全节点连环崩溃和 `P99 TPOT` 翻 3 倍？

`CUDA MPS`（Multi-Process Service）常被误用为通用多租户隔离方案，但它存在 **三个物理级致命硬伤**：
1. **故障爆炸半径 100% 共享（Single Fault Domain）**：MPS 将多个容器的 CUDA Context 合并进同一个 GPU 硬件上下文。只要其中任何一个实验性模型触发 `CUDA OOM`、非法内存访问或 `Xid` 异常，**同一张卡上的所有其他生产模型进程会瞬间全部陪葬崩溃**！
2. **HBM 内存带宽与 L2 Cache 无隔离（Noisy Neighbor）**：MPS 只能限制计算单元占比（`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`），**无法隔离 HBM3e 内存控制器带宽**。当进程 A 执行大块 Prefill 或反量化打满 `4.8 TB/s` 带宽时，进程 B 的 Decode `P99 TPOT` 会从 `13.2 ms` 暴涨至 **`46.8 ms`（`+14.5% ~ +254%` 抖动）**。
3. **显存静态死锁**：两个全参微调的 `70B FP8` 模型仅权重就需 $2 \times 36\text{ GB/GPU} = 72\text{ GB/GPU}$（`TP=2`），若再叠加第 3 个模型或高并发 KV Cache，立刻冲破 `141 GB` 红线。
- **架构师铁律**：**不同信任等级或权重大于 `35 GB/GPU` 的多模型严禁共跑 `CUDA MPS`**；小模型用 **硬件 `MIG`**，低频大模型用 **`0.65s Sleep-Wake` 权重热换入**。

---

## 📊 三大 GPU 共享机制技术矩阵与 18 模型平台 3 方案 TCO 决算表

### 表 1：`硬件 MIG` vs. `CUDA MPS` vs. `vLLM / Dynamo 0.65s Sleep-Wake` 选型矩阵

| 对比维度 | `NVIDIA 硬件 MIG`<br>(`1g.18gb / 2g.35gb / 3g.71gb`) | `CUDA MPS`<br>(算力线程百分比软切分) | `vLLM V1 / Dynamo Level-1 Sleep-Wake`<br>(`cuMemUnmap` + Host Pinned DDR5 DMA) |
| :--- | :---: | :---: | :---: |
| **硬件故障与 OOM 隔离** | ✅ **100% 物理隔离**（独立内存交叉开关） | ❌ **零隔离**（单进程崩溃拖垮整卡） | ✅ **时分独占整个 TP 域**（休眠态仅占 `0.58GB`） |
| **HBM 带宽与 L2 缓存隔离** | ✅ **100% 硬件配额隔离**（`0.0%` 抖动） | ❌ **共享争抢**（跨进程抖动 `+14.5%`） | ✅ **唤醒期独占 100% HBM 带宽**（`0.8%` 抖动） |
| **跨卡 `NVLink TP>1` 支持** | ❌ 标准 K8s 下不支持跨 MIG 切片 TP | ✅ 支持跨卡 NCCL | ✅ **原生支持 `TP=2/4/8` 并行唤醒** |
| **状态切换 / 唤醒耗时** | `0 ms`（静态常驻切片） | `0 ms`（同卡常驻竞争） | **`650 ms`（`0.65s`，比 K8s 冷启动快 `223.1×`）** |
| **最佳适用模型画像** | **`≤14B FP8`、Embedding、Reranker、护栏** | **同业务线 `ViT 编码 + Decode` 算访互补** | **占空比 `<35%` 的多部门异构 `32B/70B/MoE` 专模** |

### 表 2：`18` 模型企业 AI 平台（`240 QPS`）三方案算卡、SLA 与 3 年 TCO 对比

| 评估维度 | 方案 A：18 模型独立烟囱常驻独占<br>(`64× H200` 零共享) | 方案 B：K8s `Scale-to-Zero` 冷重启 + `MPS` 超卖<br>(`36× H200`) | 方案 C（`#694` 推荐）：`4 MIG + 12 常驻 + 8 Sleep-Wake`<br>(`24× H200` 三层共池) |
| :--- | :---: | :---: | :---: |
| **集群 GPU 总规模 (`H200 141GB`)** | `64× H200` | `36× H200` | **`24× H200`（比方案 A 省卡 `-62.5%`）** |
| **集群平均 GPU 算力利用率** | `18.4%` *(81.6% 空转)* | `54.2%` | **`78.6%`（利用率提升 `4.27×`）** |
| **常驻热模型 `P99 TTFT`** | `235.0 ms` ✅ | `680.0 ms` ❌ *(MPS 争抢)* | **`245.0 ms` ✅** |
| **低频专模突发唤醒 `P99 TTFT`** | `235.0 ms` *(常驻烧钱)* | **`145,000.0 ms` (`145s` 超时!)** ❌ | **`920.0 ms` ✅（`0.65s` 唤醒 + `0.27s` Prefill）** |
| **解码步延迟 `P99 TPOT`** | `13.2 ms` ✅ | `46.8 ms` ❌ | **`13.6 ms` ✅** |
| **双指标联合达标率 (`SLA Goodput`)** | `99.6%` | `68.2%` ❌ | **`99.5%` (`+31.3 pts` vs. 方案 B)** |
| **年化总拥有成本 (`Annual TCO`)** | `$1,391,872 / 年` | `$782,928 / 年` | **`$521,952 / 年`** |
| **3 年总 TCO 与净节省** | `$4,175,616` | `$2,348,784` | **`$1,565,856`（比方案 A 3 年净省 `$2,609,760`）** |

---

## ✅ 生产落地核对清单（Pre-Production Checklist for Architects）

- [ ] **宿主机内存按 `DDR5 ≥ 2.0× HBM`（`2,304 GB/节点`）配置并锁定 `mlock` Pinned Memory**：确保 `8× H200` 宿主机拥有充足锁页内存容纳 `6–10` 个休眠 `70B` 模型的权重副本，禁止落入 Linux Swap 分区。
- [ ] **网关配置 `1.5s` 唤醒排队保持（Request Hold-on-Wake）与最小驻留窗（`TTL = 180s`）**：当请求命中处于 `Sleep Level-1` 的模型时，AI Gateway 挂起请求并发出 `/wake_up` 指令（`650 ms` 完成），且唤醒后至少保持热态 `180 秒` 以防高频乒乓抖动（Thrashing）。
- [ ] **通过 K8s `NVIDIA GPU Operator` 动态编排 `MIG` 配置文件**：将专门承载 `Embedding / Reranker / Guardrail` 的 `4× H200` 节点标记为 `mig.config=all-2g.35gb` 或混合配置，与 `TP=2/4` 大模型节点池物理分池管理。
