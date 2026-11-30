# 第 685 篇里程碑 🏆：企业多场景 AI 平台容量总蓝图（`QPS ↔ TPM ↔ TPS ↔ PTU ↔ GPU` 三道水位线与 Little's Law 手算圣经、5 大业务场景 SLA 对齐及云端 `PAYGO/PTU` vs. 自建 `K8s/Dynamo` 3 年 TCO 拐点测算）

> **Language / 语言**: **简体中文** | [English](./enterprise-milestone-685-tpm-tps-ptu-gpu-5scenario-sla-tco-crossover-sizer-faq.en.md) · [📱 打开交互式 H5 精读页](../h5/milestone-685-tpm-tps-ptu-gpu-5scenario-sla-tco-crossover-lab.html) · [🧮 打开交互式容量计算器 (Sizer)](../reports/enterprise-milestone-685-tpm-tps-ptu-gpu-5scenario-sla-tco-crossover-sizer.html) · [🃏 7-Card 4:5 视觉评测报告](../reports/enterprise-milestone-685-tpm-tps-ptu-gpu-5scenario-sla-tco-crossover-sizer-cards.html)

---

## 核心结论卡片（3 分钟速读）

| 评估维度 | 方案 A：按部门烟囱式独占集群（Colocated vLLM + 独立夜间批处理池） | 方案 B：大一统混部 K8s 共享池（Continuous Batching + 朴素轮询） | 方案 C（#685 推荐）：统一 PD 分离共享池（`16P` 抢占式 Prefill + `12 Fast-D / 20 High-Batch-D` 双层 Decode + 夜间闲时收割 `30B` 批处理） | 生产选型收益与架构解释 |
| :--- | :--- | :--- | :--- | :--- |
| **日间在线总峰值 (`370 QPS`) + 夜间批处理 (`30B Tokens/晚`)** | 5 个业务部门各自按峰值独立建池（含 `24` 张专用夜间批处理卡） | 单一混部池承载全部在线场景，夜间跑批 | **共享弹性 Prefill (`16× H200`) + 双层隔离 Decode (`32× H200`) + 夜间复用 `40` 张日间卡跑完 `30B` 批处理（`0` 专用批处理卡）** | **消灭跨部门算力碎片与日夜潮汐闲置** |
| **所需 GPU 总卡数 (`NVIDIA H200 141GB`)** | **`128 张`** (`52P + 52D + 24 Batch`) | `80 张` (`40P + 40D` 等效混部) | **`48 张` (`16P + 12 Fast-D + 20 Batch-D`)** | **总卡数直降 `-62.5%`（立省 `80 张 H200`）** |
| **Little's Law 在途并发流与 KV 显存水位** | BF16 未压缩 KV 需 `10,090.6 GB`，各池独立预留导致显存碎片化 | 混部池共享但前缀命中率仅 `38.0%` | **`2,235.6` 在途并发流，FP8 KV 仅占 `3,807.8 GB`，前缀树亲和命中率 `87.2%`** | **`S4` 深度推理仅 `25 QPS` 却占 `1,198.8` 并发流（`50%` KV 显存）** |
| **核心场景 P99 延迟（语音 `S1` / 代码 `S2` / RAG `S3` / 推理 `S4`）** | 语音 `420ms` / RAG `2,140ms` / 推理 TPOT `36.8ms`（大量超时） | **语音 TTFT 恶化至 `690ms`（突破 `180ms` 红线 3.8 倍！）** | **语音 `138ms / 9.4ms` · 代码 `164ms / 6.8ms` · RAG `385ms / 13.6ms` · 推理 `640ms / 13.2ms`** | **5 大场景 P99 SLA 全部达标（Portfolio Goodput `99.6%`）** |
| **年度总拥有成本 (`Annual TCO`) & 3 年总 TCO** | `$2,686,976 / 年`（3 年 `$806.1 万`；若纯买断 `779 PTU` + 批处理需 **`$412.8 万/年`**） | `$1,754,144 / 年`（3 年 `$526.2 万`） | **`$1,082,400 / 年`（3 年 `$324.7 万`，折合 `$0.058 / 1M 加权 Token`）** | **比烟囱自建年省 `$160.5 万`（3 年省 `$481.4 万`），比纯买断 PTU 3 年省 `$913.7 万`（`-73.8%`）** |

![Milestone #685 5-Scenario Sizing & 3-Year TCO Crossover Architecture](../../assets/svg/enterprise-milestone-685-tpm-tps-ptu-gpu-5scenario-sla-tco-crossover-faq-summary.svg)

---

## 灵魂拷问 Q&A（Cloud & AI Solution Architect 面试与客户汇报必考）

### Q1：为什么企业规划大模型容量时，单靠“总 QPS”或“总月度 Token 量”一定会算错 GPU 卡数？如何用 `Little's Law（利特尔法则）` 和 `三道水位线公式` 精确打通 `QPS ↔ TPS ↔ TPM ↔ PTU ↔ GPU`？

**A：因为在流式自回归推理中，决定 Prefill 算力的是“每秒未命中缓存的输入 Token 速率”，而决定 Decode HBM 带宽与 KV Cache 显存容量的则是“同一时刻停留在 GPU 显存中的在途并发请求数（$N_{\text{concurrent}}$）”！**

看本篇万人规模企业的真实生产账本（日间峰值共 `370 QPS`）：
- **场景 2（IDE 代码补全 FIM）**：峰值高达 **`180 QPS`**（占全司 QPS 的 `48.6%`），但单次输出仅 $L_{\text{out}} = 64$ tokens，端到端耗时仅 $T_{\text{E2EL}} = 0.60\text{ s}$。根据 Little's Law：
  $$N_{\text{concurrent, S2}} = \text{QPS} \times T_{\text{E2EL}} = 180 \times 0.60 = \mathbf{108.0\text{ 个在途流}}$$
  仅占用 **`140.95 GB`** 的 FP8 KV Cache！
- **场景 4（`<think>` 混合深度推理 + MCP 工具调用）**：峰值仅 **`25 QPS`**（不到代码补全的 `1/7`），但受思维链长度 $L_{\text{out}} = 3,584$ tokens 影响，端到端驻留时间长达 $T_{\text{E2EL}} = 47.95\text{ s}$：
  $$N_{\text{concurrent, S4}} = 25 \times 47.95 = \mathbf{1,198.8\text{ 个在途流}}$$
  独占 **`1,899.35 GB`** 的 FP8 KV Cache——**`25 QPS` 的深度推理吃掉了全公司 `50.0%` 的活跃 KV 显存（是 `180 QPS` 代码补全的 `13.5 倍`）**！

#### 📐 架构师必备的 4 步闭环手算公式（#685 标准算式）

1. **单流生成速率 ($v_{\text{stream}}$) vs. 集群系统吞吐 ($\text{TPS}_{\text{cluster}}$) vs. 加权 `TPM / PTU` 换算**：
   $$v_{\text{stream}} = \frac{1,000}{\text{TPOT}_{\text{ms}}}\ (\text{tok/s/req}), \qquad \text{TPS}_{\text{in}} = \text{QPS} \cdot L_{\text{in}}, \qquad \text{TPS}_{\text{out}} = \text{QPS} \cdot L_{\text{out}}$$
   $$\text{TPM}_{\text{in}} = 60 \cdot \text{TPS}_{\text{in}}, \qquad \text{TPM}_{\text{out}} = 60 \cdot \text{TPS}_{\text{out}}, \qquad \text{TPM}_{\text{WCU}} = \text{TPM}_{\text{in}} + 4 \cdot \text{TPM}_{\text{out}}$$
   $$\text{PTU}_{\text{cloud}} = \left\lceil \frac{\text{TPM}_{\text{WCU}}}{\text{WCU}_{\text{per\_PTU}}\ (300,000)} \right\rceil$$
2. **第一道水位线（HBM 显存容量水位 $G_{\text{mem}}$）**：
   $$T_{\text{E2EL}} = \frac{\text{TTFT}_{\text{ms}} + L_{\text{out}} \cdot \text{TPOT}_{\text{ms}}}{1,000}, \qquad N_{\text{concurrent}} = \text{QPS} \cdot T_{\text{E2EL}}$$
   $$M_{\text{KV,total}} = N_{\text{concurrent}} \cdot \left(L_{\text{in}} + \frac{L_{\text{out}}}{2}\right) \cdot \underbrace{2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{precision}}}_{\text{Llama-3.3-70B FP8 KV} = 160\text{ KB/tok}} \cdot (1 + \alpha_{\text{frag}})$$
3. **第二道水位线（Decode HBM 带宽与 `TPOT` 屋脊线水位 $G_{\text{bw}}$）**：
   单步自回归解码必须将全部模型权重 $M_{\text{weights}}$ 和当前 Batch $B$ 的活跃 KV Cache 从 HBM 搬入计算单元。为满足 $\text{TPOT}_{\text{SLA}}$（叠加投机解码接受长度 $\tau_{\text{spec}}$）：
   $$t_{\text{step}}(B) = \frac{M_{\text{weights}} + B \cdot \bar{S} \cdot \text{KV}_{\text{bytes}}}{\text{TP} \cdot \text{BW}_{\text{HBM,eff}}} + t_{\text{comm}} \le \frac{\text{TPOT}_{\text{SLA}}}{\tau_{\text{spec}}}$$
4. **第三道水位线（Prefill 算力与 `M/G/c` P99 排队水位 $G_{\text{compute}}$）**：
   利用网关前缀树路由获得缓存命中率 $h_{\text{prefix}}$ 后，有效 Prefill 长度为 $L_{\text{eff}} = L_{\text{in}} - h_{\text{prefix}} \cdot L_{\text{shared}}$。根据 Kingman `M/G/c` 排队公式，为防止突发到达 ($C_a^2$) 与长短上下文方差 ($C_s^2$) 引发 P99 排队爆炸，Prefill 池最高安全利用率必须控制在 $\rho_{\text{max}} \le 0.72$：
   $$G_{\text{prefill}} = \left\lceil \frac{\sum_i \text{QPS}_i \cdot 2 \cdot P_{\text{active}} \cdot L_{\text{eff},i}}{\text{TFLOPS}_{\text{FP8,eff}} \cdot \rho_{\text{max}}} \right\rceil$$

---

### Q2：5 大企业核心 AI 场景（实时语音、代码补全、企业 RAG、`<think>` 深度推理、夜间 30B 批处理）的 SLA 基准与最佳并行/加速组合分别是什么？

**A：不同业务对 `TTFT`、`TPOT` 和 `E2EL` 的敏感度相差两个数量级，严禁使用同一套静态 Batch 参数混跑所有流量。下表给出 5 大场景的精确手算对位表：**

| 场景编号与业务名称 | 峰值 QPS ($L_{\text{in}} / L_{\text{out}}$) | 单流生成速率 ($1/\text{TPOT}$) | 加权 `WCU TPM` (等效 `PTU`) | Little's Law 在途并发 ($N_{\text{conc}}$) | 活跃 FP8 KV 显存 (`GB`) | P99 SLA 红线 (`TTFT / TPOT / E2EL`) | `#685` 实测 P99 (`TTFT / TPOT`) | 最佳并行切分与加速组合 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`S1` 实时全双工语音客服 (`P0`)** | `45 QPS` (`1,536 / 96`) | **`106.4 tok/s`** | `5.19M WCU/m` (`18 PTU`) | `46.8 流` (`1.04s`) | `11.76 GB` | `≤180ms` / `≤12ms` / `≤1.35s` | **`138ms / 9.4ms`** ✅ | `TP=4` NVLink + `1P:1D` + **低并发快解码池 ($B \le 24$) + `EAGLE-3` ($\tau=2.8$)** |
| **`S2` IDE 代码补全 FIM (`P0`)** | `180 QPS` (`8,192 / 64`) | **`147.1 tok/s`** | `91.23M WCU/m` (`305 PTU`) | `108.0 流` (`0.60s`) | `140.95 GB` | `≤220ms` / `≤8.5ms` / `≤0.78s` | **`164ms / 6.8ms`** ✅ | `2P:1D` + **前缀树仓库亲和路由 (`88%` 命中) + `PLD + EAGLE-3` ($\tau=3.4$)** |
| **`S3` 企业知识库 RAG 助手 (`P1`)** | `120 QPS` (`12,288 / 512`) | **`73.5 tok/s`** | `103.23M WCU/m` (`345 PTU`) | `882.0 流` (`7.35s`) | `1,755.73 GB` | `≤650ms` / `≤18ms` / `≤9.85s` | **`385ms / 13.6ms`** ✅ | `1P:2D` + **`LMCache/Mooncake` 分布式 KV + `CacheBlend` (`85%` 命中) + `FP8 KV`** |
| **`S4` `<think>` 深度推理智能体 (`P1`)** | `25 QPS` (`8,192 / 3,584`) | **`75.8 tok/s`** | `33.81M WCU/m` (`113 PTU`) | **`1,198.8 流` (`47.95s`)** | **`1,899.35 GB`** | `≤1,200ms` / `≤16ms` / `≤58.6s` | **`640ms / 13.2ms`** ✅ | `1P:6D` + **熵门控 `<EOS_THINK>` + `CoW Best-of-N` + MCP I/O 异步卸载** |
| **`S5` 夜间 `30B` 文档批处理 (`P2`)** | `130.2 QPS` (`6,144 / 1,856`) | `35.2 tok/s` | `106.00M WCU/m` (`354 PTU`) | `7,409.7 流` (`56.91s`) | `8,315.65 GB` (分波次) | `8h 窗口跑完` (`≤8.0h`) | **`6.4 小时跑完`** ✅ | **零新增显卡 CapEx！夜间 `[22:00, 06:00]` 借用 `40` 张日间卡满载高并发吞吐** |

---

### Q3：为什么“把所有业务混部在同一个 K8s Continuous Batching 池（方案 B）”会导致实时语音客服全面雪崩（`P99 TTFT = 690 ms`）？`#685` 如何用 `48 张 H200` 同时保证微秒级实时体验与高吞吐？

**A：混部池（方案 B）存在两大物理冲突：**
1. **Prefill 队头阻塞（Head-of-Line Blocking）**：当 `S3` 企业 RAG 的 `12,288-token` 长文档请求与 `S1` 实时语音的 `1,536-token` 请求进入同一个 FIFO 队列时，哪怕开启了 Chunked Prefill，长请求的分块仍会把语音的首字等待推高至 **`690 ms`**（超出 `180 ms` 红线 `3.8 倍`）；
2. **Decode Batch 大小冲突**：`S3/S4` 为了追求高吞吐与低成本，需要将单实例 Decode Batch 拉高到 $B = 96 \sim 128$（此时 `TPOT` 约 `13–14 ms`）；而 `S1` 语音和 `S2` 代码补全要求 `TPOT ≤ 8.5–12 ms`，一旦被塞入高并发大 Batch，HBM 带宽读取 `3.65 TB` KV Cache 的耗时直接把代码补全的 `TPOT` 拖慢至 `18.2 ms`！

**`#685` 的“一池共享 Prefill + 双层隔离 Decode + 夜间潮汐收割”解法（仅需 `48× H200`）：**
- **第一层：共享抢占式 Prefill 池（`16× H200`）**：所有 4 类日间在线场景共享 `16` 张 Prefill 卡以实现跨时段统计复用，但开启 **512-Token 分块级绝对优先级抢占（`P0 Voice/Code` 可在 `< 8 ms` 内插队抢占 `P1 RAG/Reasoning` 的下一个 Chunk）**，配合网关前缀树路由（`87.2%` 命中率），将语音 `P99 TTFT` 死死锁定在 **`138 ms`**；
- **第二层：按延迟敏感度物理隔离的双层 Decode 池（`12 Fast-D + 20 High-Batch-D = 32× H200`）**：
  - **`Tier-1 Fast-Latency Decode Pool (12× H200)`**：专供 `S1` 语音与 `S2` 代码补全，严格限制单副本并发 $B \le 24$，配合 `EAGLE-3 / PLD` 投机解码，实现 **`9.4 ms` / `6.8 ms` P99 TPOT**；
  - **`Tier-2 High-Batch Decode Pool (20× H200)`**：专供 `S3` RAG 与 `S4` `<think>` 推理，承载 `2,080.8` 个长驻流（`3.65 TB` FP8 KV），配合 `MTP` 与 MCP 工具调用期间异步卸载，实现最高每卡产出；
- **第三层：夜间闲时潮汐收割（`0` 专用批处理卡）**：每天 `22:00–06:00` 在线流量回落至 `< 15%` 时，Kubernetes KEDA 自动将 `40` 张日间 H200 切换为高吞吐 Parquet 批处理模式，仅需 **`6.4 小时`** 即可扫完 `30B Tokens` 的夜间文档抽取与评测任务，直接省掉方案 A 中 **`24 张专用批处理 H200`（年省 `$50.4 万`）**！

---

### Q4：面对公有云 `Serverless PAYGO`、预留吞吐 `Azure PTU` 与自建 `K8s/AKS + NVIDIA Dynamo / SGLang`，企业 3 年 TCO 的精确成本拐点（Crossover Point）在哪里？

**A：取决于企业的“日均加权 Token 消耗量（`WCU/day`）”与“日夜综合算力满载率（Duty Cycle）”：**

| 演进阶段与日均流量规模 | 等效集群综合利用率 | 方案 1：`Serverless PAYGO` 年成本 | 方案 2：`混合 PTU (70% 底座 + 30% PAYGO)` 年成本 | 方案 3：`自建 K8s/AKS + Dynamo/SGLang` 年成本（含 SRE 与网络电费） | 首席架构师最佳选型建议 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **阶段 1：种子探索期 (`0.8B 加权 WCU / 天`)** | `~8.0%` | **`$189,800 / 年` ✅** | `$360,000 / 年` | `$410,688 / 年` | **选 `Serverless PAYGO`**：流量高度脉冲、夜间空载，零保底月租最划算 |
| **阶段 2：部门推广期 (`3.5B 加权 WCU / 天`)** | `~22.0%` | `$830,375 / 年` | **`$612,000 / 年` ✅** | `$662,592 / 年` | **选 `70% PTU 预留 + 30% PAYGO 溢出`**：锁定 SLA 且免去自建推理团队人力成本 |
| **阶段 3：规模拐点期 (`8.5B 加权 WCU / 天`)** | **`~32.0%`（黄金拐点！）** | `$2,016,625 / 年` | `$1,140,000 / 年` | **`$914,496 / 年` ✅** | **跨越 `8.5B WCU/天`（`32%` 利用率）拐点：启动自建 `AKS/K8s + PD 分离` 集群** |
| **阶段 4：全企生产期 (`51.2B 加权 WCU / 天` · 本案)** | **`68.5%`（含夜间 30B 跑批）** | `$12,147,200 / 年` | `$4,128,000 / 年` | **`$1,082,400 / 年` ✅** | **选 `#685` 统一 PD 池 + 夜间潮汐收割：比纯 PTU 省 `-73.8%`（年省 `$304.6 万`，3 年省 `$913.7 万`）** |

---

## 生产落地核对清单（SA Pre-Production Checklist）

- [ ] **Little's Law 在途并发显存核验**：严禁按 QPS 比例分配 Decode 卡，必须按 $N_{\text{concurrent}, i} = \text{QPS}_i \times T_{\text{E2EL}, i}$ 核算每类业务的活跃 KV Cache 显存（重点监控 `<think>` 推理与多轮 Agent 流）。
- [ ] **P0/P1/P2 三级 QoS 分块抢占与双层 Decode 隔离**：在共享 Prefill 池开启 `512-token` 粒度 `P0` 优先抢占，并将实时语音/代码补全（`Fast-D Pool`, $B \le 24$）与长文档 RAG/深度推理（`High-Batch-D Pool`）在 Decode 侧物理分池。
- [ ] **日夜潮汐 KEDA 自动扩缩与 Parquet 前缀聚类**：配置 `22:00–06:00` 自动将空闲在线节点重标定为离线 Batch Worker，并对离线任务按共享 System/Template 前缀排序以保持 `≥ 90%` Prefix Cache 命中率。
- [ ] **全部定量结论可一键复核**：运行 `python experiments/enterprise_milestone_685_tpm_tps_ptu_gpu_5scenario_sla_tco_crossover_sizer/run.py` 即可重新生成 `results.json` 全部数据。
