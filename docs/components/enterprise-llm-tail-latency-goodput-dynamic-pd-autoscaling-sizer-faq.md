# 企业大模型长尾延迟（`P50 / P90 / P99`）根因诊断、`SLA Goodput` 工程与 `Dynamo / Mooncake` 亚秒级 `PD` 角色热翻转容量测算指南（`#688`）

> **Language / 语言**: **简体中文** | [English](./enterprise-llm-tail-latency-goodput-dynamic-pd-autoscaling-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/tail-latency-goodput-pd-autoscaling-sizer-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-llm-tail-latency-goodput-dynamic-pd-autoscaling-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-llm-tail-latency-goodput-dynamic-pd-autoscaling-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_llm_tail_latency_goodput_dynamic_pd_autoscaling_sizer/run.py)

---

## 📌 3 分钟核心结论卡片（Executive Summary for Cloud & AI Solution Architects）

在企业级大模型生产平台中，**“按平均延迟（`P50`）做完了 GPU 容量估算，上线后 `P50 TTFT = 285 ms` 表现极佳，但 `P99 TTFT` 飙升至 `4,850 ms`（`P99/P50 = 17.02×`）、`P99 TPOT` 恶化至 `58.4 ms`（`P99/P50 = 4.23×`），导致近一半（`48.2%`）请求违反 SLA、有效吞吐（`Goodput`）跌至 `51.8%`”** 是最常见的架构事故。针对 **`220 QPS` 峰值（`145 QPS` 均值，重尾输入分布：均值 $L_{\text{in}}=4,096$、`P90` $=12,288$、`P99` $=32,768$ Tokens，输入长度变异系数平方 $C_s^2 = 6.8$，输出均值 $L_{\text{out}}=512$）** 的 `Qwen2.5-72B / Llama-3.3-70B-FP8 (TP=2 on H200)` 集群，本指南给出可复核手算推导与架构解方：

1. **揭穿重尾长尾延迟放大定律（Kingman `M/G/c` 公式）：为什么混部集群在 `78%–85%` 利用率下 `P99` 必然雪崩？**
   $$\mathbb{E}[W_q] \approx \left(\frac{\rho}{1 - \rho}\right) \cdot \left(\frac{C_a^2 + C_s^2}{2}\right) \cdot \frac{\mathbb{E}[S]}{c}$$
   - 在传统微服务中，请求处理耗时方差极小（$C_s^2 \approx 0.2$）；而在企业混合 RAG/Agent 场景中，Prompt 从 `256` 到 `32,768` Tokens 跨度达 `128×`，服务时间变异系数平方高达 **$C_s^2 = 6.8$**（突发到达 $C_a^2 = 2.4$）。
   - 当集群利用率推至 $\rho = 0.85$ 时，$\frac{\rho}{1-\rho} \times \frac{C_a^2+C_s^2}{2} = 5.67 \times 4.60 = \mathbf{26.1\times}$ 排队放大！单个 `32K` 长请求在单 FIFO 队列中造成严重队头阻塞（HoL Blocking），贡献 **`+3,420 ms`** `P99 TTFT` 尖刺。
2. **量化划定 `Chunked Prefill` 混部 vs. `PD 分离` 的三维切换边界（3D Crossover Boundary）**：
   - **何时 `Chunked Prefill (chunk=2048)` 单池混部足够？** 仅当同时满足：① $L_{\text{in}} \le 2,048$ 且长尾方差小（$C_s^2 \le 1.5$）；② 延迟 SLA 宽松（$\text{P99 TPOT} \ge 30\text{ ms}$）；③ 集群规模 $< 8$ 张 GPU（无 RDMA 专网）。
   - **何时必须切换 `PD 分离`？** 一旦 **$L_{\text{in}} \ge 4,096$（或 $C_s^2 \ge 2.5$）且要求严苛交互 SLA（$\text{P99 TPOT} \le 20\text{ ms}$）**，即使开启 `2,048` 块大小的 `Chunked Prefill`，将该 Prefill 块捎带进 `B=64` 的 Decode 批次也会令该步耗从 `12.8 ms` 暴涨至 **`58.4 ms`（`4.56×` 周期性卡顿）**！切换 `PD 分离` 可将 `P99 TTFT` 提速 **`2.69×–13.47×`**、`Goodput` 提升 **`+25.3 ~ +47.8 pts`**。
3. **三车道长度分桶（Length-Bucketed Scheduling）+ `Dynamo / Mooncake` `1.8s` 亚秒级 `Flex-PD` 角色热翻转（`44× H200` 省卡 `-52.2%`，3 年净省 `$302.7万`）**：
   - **消除队头阻塞**：网关按 Prompt 长度切分三车道（`Fast ≤2K` / `Medium 2K–16K` / `Heavy >16K`），将每车道内部变异系数从 $C_s^2 = 6.8$ 压降至 **`0.65`**，排队等待直降 **`-97.2%`（`3,420 ms → 95 ms`）**。
   - **消除 Prefix 缓存失效风暴与 K8s 冷启动延迟**：当新文档批量灌入导致 Prefix 命中率从 `65%` 骤降至 `20%` 时，有效 Prefill 算力需求瞬间暴涨 **`2.29×`**。传统 K8s `HPA` 拉起新容器加载 `72 GB` 权重需 **`180 s`**；采用 **`6× H200 Flex-PD` 弹性热池（`14P + 6 Flex-PD + 24D = 44× H200`）**，通过常驻权重共享内存与 `1.8s` 排空切换，将突发 `P99 TTFT` 尖刺从 `1,180 ms` 压至 **`48 ms`（`-95.9%`）**。
   - **总体收益**：相比为凑够 SLA 被迫将利用率压低到 `52%` 的暴力扩卡混部方案（**`92× H200`**，`$200.9万/年`），**方案 C（`44× H200`）减少 `-52.2%` GPU 卡数**，将 `P99 TTFT` 从 `4,850 ms` 压至 **`360 ms`（`13.47×` 提速，`P99/P50 = 1.71×`）**，`P99 TPOT` 压至 **`13.4 ms`（`4.36×` 提速，`P99/P50 = 1.24×`）**，`SLA Goodput` 从 `51.8%` 跃升至 **`99.6%`**，3 年总 TCO 净省 **`$3,027,264`（`$99.96万/年`，每百万有效 Goodput Token 成本仅 `$0.203`）**。

![企业大模型 P50/P90/P99 长尾延迟根因诊断、SLA Goodput 与弹性 PD 热翻转架构图](../../assets/svg/enterprise-llm-tail-latency-goodput-dynamic-pd-autoscaling-sizer-faq-summary.svg)

---

## 🔍 架构师灵魂拷问（Core Architecture Q&A）

### Q1：为什么压测时用固定长度 Prompt（如 `4,096` 输入）测出 `64× H200` 在 `80%` 利用率下完全达标，一上生产真实流量 `P99 TTFT` 就暴涨 `17×` 到 `4.85s`？

很多团队用固定长度合成流量做压测（此时服务时间方差 $C_s^2 \approx 0$），完全掩盖了真实生产流量的 **重尾排队效应（Heavy-Tail Queueing Amplification）** 与 **5 大长尾尖刺根因**：

| 生产长尾尖刺病因编号与机理 | 混部未治理时对 `P99` 的恶化贡献 | 影响的 SLA 指标 | `#688` 生产级架构治理手段 | 治理后残余耗时 | 削减幅度 |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **`P1` 重尾长请求队头阻塞（HoL Blocking, $C_s^2=6.8$）**<br>1 个 `32K` 长文档请求排在 16 个 `1K` 对话请求前面 | **`+3,420.0 ms`** | `P99 TTFT`<br>(排队等待 $W_q$) | **3 车道长度分桶路由**（`≤2K` / `2K–16K` / `>16K`）+ 分块抢占，单车道 $C_s^2$ 降至 `0.65` | **`95.0 ms`** | **`-97.2%`** |
| **`P2` `Chunked Prefill` 捎带抢占 Decode 批次**<br>`2,048` 词 Prefill 块混入 `B=64` Decode 迭代步 | **`+45.6 ms / step`** | `P99 TPOT / ITL`<br>(`12.8 → 58.4 ms`) | **严格 `PD 分离`（Prefill 与 Decode 物理池隔离）** | **`0.6 ms`** | **`-98.7%`** |
| **`P3` Prefix 缓存冷未命中突发（`h: 65% → 20%`）**<br>有效 Prefill 计算量突增 `2.29×`，K8s 容器扩容慢 `180s` | **`+1,180.0 ms`** | 流量突发期 `P99 TTFT` | **`Dynamo / Mooncake` `6× H200 Flex-PD` 热角色翻转池**（无需重载权重，`1.8s` 完成 `D ↔ P` 切换） | **`48.0 ms`** | **`-95.9%`** |
| **`P4` Decode HBM 显存满溢（`>92%`）同步驱逐重算**<br>长输出耗尽 KV 块触发同步 Preemption 重新 Prefill | **`+1,450.0 ms`** | `P99 E2EL` & 生成中途卡死 | **`82%` 软水位准入控制 + `LMCache` PCIe Gen5 Host-DRAM 异步换出** | **`14.0 ms`** | **`-99.0%`** |
| **`P5` Python Gen-2 GC 停顿（`42ms`）+ RDMA 队列拥塞**<br>Worker 进程垃圾回收停顿与跨机 KV 传输抢占集合通信 | **`+64.0 ms`** | `P99 TPOT` 偶发毛刺 | **Worker 循环 `gc.freeze()` + 空闲钩子手动 GC + 双 DSCP（`TC6/TC3`）逐层异步传输** | **`1.2 ms`** | **`-98.1%`** |

---

### Q2：`Continuous Batching + Chunked Prefill`（混部）与 `PD 分离`（Prefill-Decode Disaggregation）的精确选型分界线在哪里？

在架构评审中，切忌“一刀切全上 PD 分离”或“盲目迷信 Chunked Prefill 万能”。下表给出了实测验证的 **三维选型决策边界**：

| 业务负载特征与 SLA 等级 | 混部 `Chunked Prefill (2048)` `P99 TTFT / TPOT` | 混部 `SLA Goodput` | `PD 分离` (`#688`) `P99 TTFT / TPOT` | `PD 分离` `SLA Goodput` | 解决方案架构师（SA）选型裁决 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **短对话 / 意图分类**<br>($L_{\text{in}} \le 1,536,\ C_s^2 \le 1.2$,<br>SLA: $\text{TPOT} \le 35\text{ ms}$) | `185.0 ms` / `18.4 ms` | **`98.8%`** | `170.0 ms` / `12.2 ms` | **`99.6%`** | ✅ **直接用单池混部 `Chunked Prefill`**：运维简单、无需 RDMA 网络，`<8` 卡规模性价比最高 |
| **中等企业知识库 RAG（临界点）**<br>($L_{\text{in}} = 4,096,\ C_s^2 = 2.8$,<br>SLA: $\text{TPOT} \le 20\text{ ms}$) | `780.0 ms` / `36.5 ms`<br>*(TPOT 违约 1.83×)* | `74.2%` | **`290.0 ms` / `13.1 ms`** | **`99.5%`** | ⚖️ **精确切换临界点（Crossover）**：一旦要求 $\text{P99 TPOT} \le 20\text{ ms}$ 且 $L_{\text{in}} \ge 4\text{K}$，必须切 `PD 分离`（`TTFT` 快 `2.69×`，Goodput `+25.3 pts`） |
| **重尾 Agent / 长文档多跳分析**<br>(均值 $4\text{K}$, $\text{P99}=32\text{K},\ C_s^2 = 6.8$,<br>SLA: $\text{TTFT}\le 500\text{ms},\ \text{TPOT}\le 20\text{ms}$) | `4,850.0 ms` / `58.4 ms`<br>*(全面雪崩)* | `51.8%` | **`360.0 ms` / `13.4 ms`** | **`99.6%`** | 🚀 **强制采用“三车道长度分桶 + 弹性 `PD 分离`”**：`P99 TTFT` 提速 **`13.47×`**，`P99 TPOT` 提速 **`4.36×`**，Goodput 净增 **`+47.8 pts`** |

---

### Q3：如何手算 Prefix 缓存命中率骤降时的 `xP:yD` 配比漂移，以及为什么需要 `Dynamo / Mooncake` 亚秒级 `Flex-PD` 热翻转？

设集群峰值 $Q = 220\text{ QPS}$，平均输入 $L_{\text{in}} = 4,096$，单台 `TP=2 H200` Prefill 实例有效吞吐为 $R_{\text{prefill}} = 72,000\text{ Tok/s}$：

1. **稳态（Prefix 命中率 $h_{\text{steady}} = 65\%$）所需的 Prefill 卡数**：
   $$\text{Effective Prefill Tok/s}_{\text{steady}} = 220 \times 4,096 \times (1 - 0.65) = 315,392\text{ Tok/s}$$
   $$N_{P,\text{steady}} = \left\lceil \frac{315,392}{72,000 \times 0.72\text{ (安全水位)}} \right\rceil \times 2\text{ GPUs/rep} = 7\text{ replicas} \times 2 = \mathbf{14\times\text{H200}}$$
2. **突发态（批量新文档上传或新营销活动，Prefix 命中率跌至 $h_{\text{burst}} = 20\%$）所需的 Prefill 卡数**：
   $$\text{Effective Prefill Tok/s}_{\text{burst}} = 220 \times 4,096 \times (1 - 0.20) = 720,896\text{ Tok/s}\quad (\mathbf{2.29\times\text{ 算力激增！}})$$
   $$N_{P,\text{burst}} = 10\text{ replicas} \times 2 = \mathbf{20\times\text{H200}}\quad (\text{需立刻增补 } \mathbf{+6\times\text{H200}})$$
3. **为什么传统 Kubernetes `HPA` 完全救不了 `P99`？**
   - 传统 K8s 扩容新 Pod、拉取镜像、从共享存储读取 `72 GB` 权重并初始化 CUDA Graph 需要 **`140–180 秒`**，而流量尖刺在前 `15 秒` 就已将 Prefill 队列打爆至 `>4,000 ms`。
   - **方案 C 的 `Flex-PD` 亚秒级热翻转**：在 `44× H200` 集群中配置 **`14P (常驻 Prefill) + 6 Flex-PD (热弹性双向卡) + 24D (常驻 Decode)`**。因为 Prefill 和 Decode 使用完全相同的模型权重（`72 GB FP8`），当网关检测到 Prefill 排队深度 $Q_P > 12$ 或命中率 $h < 40\%$ 时，立即将 `6 张 Flex-PD` 卡标记为 `Draining-Decode`（停止接新 Decode 流，将存量少量 KV 在 **`1.8 秒`** 内通过 RDMA 迁移至其余 `24D` 卡），瞬间切换为 Prefill 实例，使总 Prefill 算力在 `1.8s` 内从 `14P` 跃升至 **`20P`**！

---

## 📊 三大生产方案容量、`P50/P90/P99` 尾延迟、`Goodput` 与 3 年 TCO 全景对比表

| 评估维度 | 方案 A：单池混部 `Chunked Prefill (2048)`<br>(`64× H200` 违约 / `92× H200` 暴力降载保 SLA) | 方案 B：静态固定 `PD 分离`<br>(`18P + 38D = 56× H200`，单 FIFO 队列 + K8s 扩容) | 方案 C（`#688` 推荐）：三车道分桶 `PD` + `1.8s` 热翻转<br>(`14P + 6 Flex-PD + 24D = 44× H200` + `82%` 水位护栏) |
| :--- | :---: | :---: | :---: |
| **部署总卡数 (`H200 141GB`)** | `64× H200` *(SLA 达成需 **`92× H200`**)* | `56× H200` (`18P + 38D`) | **`44× H200` (`14P + 6 Flex + 24D`，比达标混部省 `-52.2%`)** |
| **首字延迟 `TTFT` (`P50 / P90 / P99`)** | `285 ms` / `1,640 ms` / **`4,850 ms`** ❌ | `220 ms` / `610 ms` / **`1,420 ms`** ❌ | **`210 ms` / `295 ms` / `360 ms`** ✅ *(提速 `13.47×`)* |
| **`TTFT` 长尾放大比 (`P99 / P50`)** | **`17.02×`** *(严重队头阻塞)* | `6.45×` *(突发期 Prefill 饥饿)* | **`1.71×`** *(极致收敛)* |
| **解码步延迟 `TPOT` (`P50 / P90 / P99`)** | `13.8 ms` / `34.2 ms` / **`58.4 ms`** ❌ | `11.2 ms` / `13.8 ms` / **`16.2 ms`** ✅ | **`10.8 ms` / `12.1 ms` / `13.4 ms`** ✅ *(提速 `4.36×`)* |
| **`TPOT` 长尾放大比 (`P99 / P50`)** | **`4.23×`** *(Prefill 块周期性卡顿)* | `1.45×` | **`1.24×`** *(丝滑流式输出)* |
| **双指标联合达标率 (`SLA Goodput`)** | **`51.8%`** *(仅 `114.0` 有效 QPS)* | `81.5%` (`179.3` 有效 QPS) | **`99.6%` (`+47.8 pts`，`219.1` 有效 QPS)** |
| **年化总拥有成本 (`Annual TCO`)** | `$1,431,552` *(92卡达标需 **`$2,008,704/年`**)* | `$1,260,672 / 年` | **`$999,616 / 年`** |
| **3 年总 TCO 与净节省** | `$4,294,656` *(92卡达标需 **`$6,026,112`**)* | `$3,782,016` | **`$2,998,848`（比达标混部 3 年净省 `$3,027,264`）** |
| **每百万有效达标 Token 成本** | `$0.564 / 1M Goodput Tokens` | `$0.312 / 1M Goodput Tokens` | **`$0.203 / 1M Goodput Tokens` (`-64.0%`)** |

---

## ✅ 生产落地核对清单（Pre-Production Checklist for Architects）

- [ ] **禁止仅用 `P50` 或固定长度 Prompt 验收容量**：压测脚本必须注入真实业务的对数正态/双峰 Prompt 长度分布（包含 `P90 = 12K`、`P99 = 32K` 请求，复现 $C_s^2 \ge 5.0$），并以 **`SLA Goodput`（同时满足 `TTFT ≤ SLA` 且 `TPOT ≤ SLA` 的请求占比 $\ge 99\%$）** 作为唯一上线准入指标。
- [ ] **网关层开启三车道长度分桶路由（3-Lane Length-Bucketed Queueing）**：在 `Envoy AI Gateway / Higress / Dynamo Router` 中按 Token 数将请求分流至 `Fast Lane (≤2K)`、`Standard Lane (2K–16K)` 与 `Heavy Lane (>16K, Chunked Preemptible)`，严禁 `32K` 批处理文档阻塞实时短对话。
- [ ] **部署 `Flex-PD` 亚秒级热翻转池替代冷启动 K8s HPA**：预留 `10%–15%` GPU 作为 `Flex-PD` 双向热实例，基于 Prefill 排队深度 $Q_P$ 与 Prefix 命中率 $h$ 触发 `1.8s` 零权重重载切换。
- [ ] **设置 `82%` Decode HBM 软水位与 `gc.freeze()`**：当单实例 KV 占用达 `82%` 时立即停止向该节点路由新会话并异步卸载冷块至 Host-DRAM，在 Worker 进程初始化完成后执行 `gc.freeze()` 消除 `42 ms` Python GC 停顿毛刺。
