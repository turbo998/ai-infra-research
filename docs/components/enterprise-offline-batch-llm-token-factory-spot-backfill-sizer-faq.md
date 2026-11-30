# 企业日均百亿 Token 离线批处理大模型工厂（Offline/Batch LLM Token Factory）、闲时回填（Idle Backfill）与前缀分桶 Spot 流水线容量规划指南（`#674`）

> **Language / 语言**: **简体中文** | [English](./enterprise-offline-batch-llm-token-factory-spot-backfill-sizer-faq.en.md) · [📱 打开交互式 H5 精读页](../h5/offline-batch-llm-token-factory-spot-backfill-sizer-lab.html) · [🧮 打开交互式容量计算器](../reports/enterprise-offline-batch-llm-token-factory-spot-backfill-sizer.html) · [🃏 打开 7-Card 4:5 视觉评测卡](../reports/enterprise-offline-batch-llm-token-factory-spot-backfill-sizer-cards.html) · [📊 可复核 Python 模型](../../experiments/enterprise_offline_batch_llm_token_factory_spot_backfill_sizer/run.py)

![企业百亿 Token 离线批处理大模型工厂与 Spot 闲时回填架构总结图](../../assets/svg/enterprise-offline-batch-llm-token-factory-spot-backfill-faq-summary.svg)

---

## 1. 一句话核心结论（Executive Summary · 30 秒看懂）

当金融、电商、法律或内容平台需要在**每晚 `12 小时` 批处理窗口（`20:00–08:00`）**内用 `Llama-3.3-70B` 处理 **`1,000 亿（100B）Tokens/天`**（`5,000 万篇`文档/天，每篇平均 `1,600` 输入 Token［含 `800` 共享抽取 Schema/Rubric + `800` 独立文档］+ `400` 结构化 JSON 输出 Token = `2,000` Tokens/篇）时：
1. **云厂商 5 折托管 Batch API（Option A）的账单与 SLA 陷阱**：即便享受 5 折批处理价格（`$0.65 / 1M Input`、`$2.20 / 1M Output`），日均 `100B` Tokens 的账单高达 **`$82,000/天`（`$2,993万/年`，综合成本 `$0.8200 / 1M Tokens`）**；且云端 Batch API 仅承诺 `24 小时` 尽力而为窗口，在 **`18.5%` 的高峰夜无法在次日 `08:00` 晨会前交卷（`P99 = 21.8h`）**。
2. **把离线批处理当在线 FIFO 队列跑（Option B，`TP=4 BF16` 随机乱序）的算力灾难**：50 套抽取模板随机乱序到达导致 KV 前缀缓存频繁驱逐（命中率跌至 **`14.2%`**），且长短文档混在一个 Batch 内造成 **`38.6%` 的长度木桶空泡**，单卡有效吞吐仅 **`6,450 tok/s/GPU`**，需租用 **`360 张按需 H200`（`$16,416/天`，`$599.2万/年`）**。
3. **天真 Spot 集群 + `TP=8` 过度切分 + 4 小时大任务无断点（Option C）的抢占浪费**：离线任务无首字 `TTFT` 和单步 `TPOT` 限制，盲目用 `TP=8` 浪费机内 NVLink `AllReduce` 通信；且 `4 小时` 单体分片在每节点 `4.5%/h` Spot 驱逐率下损失 **`28.4%` 的已生成算力**，`P99` 完工拖延至 **`15.4 小时`**。
4. **破局黄金标准（Option D：两级离线排序器［模板前缀聚类 + 长度分桶］+ `TP=2 FP8` 超大并发引擎 + 在线集群 `32× H200` 夜间零成本回填 + `76× Spot H200` `60 秒` Parquet 微片断点续传）**：
   - **为什么离线批处理必须用 `TP=2 FP8` 而非 `TP=8`**：`70B FP8` 权重仅占 `72 GB`（`TP=2` 每卡仅占 `36 GB`），在双卡 `H200 (2×141 = 282 GB)` 上腾出高达 **`200 GB` 的 `FP8 KV Cache` 池**，单副本并发序列数拉满至 **`B = 512`**（单步 `TPOT = 88ms` 对离线完全无感），消除跨 8 卡 `AllReduce` 税！
   - **两级离线重排（Two-Stage Offline Sorter）**：先按 `Template_ID` 聚类连续下发，将前缀缓存命中率从 `14.2%` 拉升至 **`98.6%`**（直接砍掉近半输入 Prefill 算力）；再按 `(L_in, Max_L_out)` 长度分桶，将批次空泡从 `38.6%` 压至 **`4.2%`**，单卡有效吞吐飙升 **`3.44 倍`（`22,200` vs. `6,450 tok/s/GPU`）**！
   - **白天在线集群夜间回填 + `60s` 微片 Spot 容错**：所需总卡数从 `360 张` 骤降至 **`108 张 H200`（省卡 `70.0%`）**；其中直接借用白天在线服务集群夜间（`20:00–08:00`）闲置的 **`32 张 H200`（零增量硬件成本，白捡 `30.8%` 吞吐）**，仅需弹性租用 **`76 张 Spot H200`**，配合每 `4,096 篇`文档（约 `60 秒`）原子提交一次 Parquet 微片，将 Spot 抢占损耗从 `28.4%` 压至 **`0.8%`**，`11.4 小时` 稳稳完赛，日成本仅 **`$1,190/天`（`$0.0119 / 1M Tokens`，比云端 Batch API 便宜 `68.9 倍 / -98.55%`，年省 `$2,949.6万`）**！

---

## 2. 灵魂拷问 Q&A（架构师白天防延误、晚上省千万预算的 4 个核心问题）

### Q1：为什么在线推理普遍推荐 `TP=4` 或 `TP=8`，而离线批处理（Offline Batch Token Factory）必须降到 `TP=2 FP8`（甚至单卡 `TP=1`）？
- **在线推理受限于单用户 `TPOT <= 25ms`（HBM 带宽墙）**：为了让人类用户感觉打字流畅，每秒必须读取整个 `70 GB` 权重 `40 次`（`40 tok/s/user`），单卡 HBM 带宽不够，必须用 `TP=4/8` 聚合多卡 HBM 带宽。
- **离线批处理只看全集群 `Tokens/s/GPU`（算力与显存容量墙）**：离线批处理不在乎单个文档是 `10 秒` 还是 `35 秒` 生成完（`TPOT = 88ms` 完全可接受），只要 **`512` 篇文档同时在一个 Batch 里做矩阵乘（GEMM）**，就能把 Tensor Core 算力利用率推入深度 Compute-Bound 饱和区！
- **定量手算**：在 `H200 (141 GB)` 上，`Llama-3.3-70B FP8` 权重约 `72 GB`。采用 `TP=2`（2 张 H200 组成一个副本）：
  $$\text{每卡权重显存} = \frac{72\text{ GB}}{2} = 36\text{ GB}, \quad \text{双卡可用 FP8 KV 显存池} \approx 2 \times (141 - 36 - 5) = 200\text{ GB}$$
  由于 `Llama-3.3-70B (GQA 8 KV Heads)` 在 `FP8 KV` 下每 Token 仅占 `160 KB`（双卡合计），`200 GB` 可同时容纳 **`1,250,000` 个 KV Tokens**（即 `512` 篇 `2,000-Token` 文档同时并跑），且每次前向只需在 2 张卡间做 NVLink 规约，单卡有效吞吐比 `TP=8` 提升 **`1.42 倍`**！

### Q2：为什么随机 FIFO 消费 Kafka/SQS 队列会让离线批处理吞吐暴跌 `71%`？“两级离线重排器（Two-Stage Offline Sorter）”怎么设计？
1. **第一级：按模板/系统提示词哈希聚类（`GROUP BY Template_Hash`）**：
   - 企业每晚 `5,000 万`篇文档通常归属于 `50` 种业务抽取 Schema（每种平均 `100 万`篇，共享 `800 Token` 的复杂 Few-Shot 抽取规则）。
   - 若按随机到达顺序（FIFO）混发，GPU 显存中的 Prefix Cache 不断在不同模板间抖动淘汰，命中率仅 **`14.2%`**；
   - 若在调度层先按 `Template_Hash` 聚合，把同一模板的 `100 万`篇文档绑定路由给固定的 `TP=2` Worker 连续处理，`800 Token` 共享前缀只需在第一篇文档算一次，后续 `999,999` 篇 **`100%` 命中显存前缀缓存（整体命中率 `98.6%`）**，直接省去全晚 **`49.3%` 的输入 Prefill 计算量**！
2. **第二级：模板内按 `(L_in, Estimated_L_out)` 长度分桶（Length Bucketing）**：
   - 将短文档（如 `600 Token` 客服工单）与长文档（如 `6,000 Token` 合同）切入不同微批次（Micro-Shard），消除同一 Batch 内短请求提前结束、长请求独占流式槽位的木桶气泡（从 **`38.6%` 降至 `4.2%`**）。

### Q3：用 3.7 折的 Spot 抢占式 GPU 跑百亿 Token 批处理，如何保证每晚 `08:00` 前 `100%` 准时交卷且抢占浪费 `<1%`？
- **切忌 `4 小时` 大任务块（Option C 的反模式）**：如果每个 Worker 领一个 `4 小时` 的大文件块，跑完才落盘，一旦在第 `3.5 小时` 收到云厂商 `30–120 秒` Spot 回收通知，整块作废，平均浪费 **`28.4%`** 算力。
- **`60 秒` 原子 Parquet 微片（Micro-Shard Atomic Checkpointing）**：
  - 调度器将 `5,000 万`篇文档切分为 **`12,207` 个微片（每个微片 `4,096` 篇文档，单 `TP=2` 副本仅需 `~60 秒` 处理完）**；
  - Worker 每跑完一个微片，立即以原子对象名 `s3://batch-out/date=YYYY-MM-DD/shard_id=04812.parquet` 写入对象存储并标记位图；
  - 收到云端 `SIGTERM` Spot 抢占信号时，Worker 若距当前微片结束 `<25s` 则加速冲刺写完，否则立即丢弃当前微片（平均仅损失 `30 秒` 进度），由其他存活节点接管重跑，全晚 Spot 抢占浪费压至 **`0.8%`**！

### Q4：如何把白天服务在线流量的 `32 张 H200` 在夜间（`20:00–08:00`）“零成本”并入离线 Token 工厂，并在早高峰前无损归还？
- **潮汐分时复用（Nightly Idle Backfill）**：企业在线 Copilot/客服流量在夜间 `20:00–08:00` 通常跌至白天的 `15%–25%`，白天 `48 张 H200` 在线集群可安全缩容腾出 **`32 张 H200`**。
- **K8s 优先级抢占与 `07:30` 优雅排水（Graceful Drain）**：
  - 将离线 Token Factory Pod 设为低优先级（`PriorityClass: batch-backfill`），在 `20:00` 自动挂载到闲置的 `32 张 H200` 上（组建 `16` 个 `TP=2 FP8` 副本，免费提供 **`71.0 万 tok/s`**，承担全晚 **`30.8%` 的百亿 Token 产能**）；
  - 次日早晨 `07:30`（早高峰前 `30 分钟`），控制器停止向这 `32 张` 回填卡派发新微片，仅需等待当前 `60 秒` 微片落盘即可平滑切回在线 PD 推理集群，零请求丢失！

---

## 3. 四大架构方案定量对比矩阵（`100B Tokens/Day` · `Llama-3.3-70B` · `12h` 夜间窗口）

| 评估维度 | Option A：云托管 Batch API（5 折 24h 队列） | Option B：天真 FIFO 按需集群（`TP=4 BF16` 无排序） | Option C：粗放 Spot 集群（`TP=8 FP8` + 4h 大分片） | Option D：两级前缀-长度排序 + `TP=2 FP8` + `32` 卡回填 + `60s` Spot 微片（推荐） |
| :--- | :--- | :--- | :--- | :--- |
| **并行与精度配置** | 云端全托管 Serverless Batch | `TP=4 BF16`（随机到达顺序） | `TP=8 FP8`（通信过重 + 4h 分片） | **`TP=2 FP8`（`200 GB` KV 池，`B=512`）** |
| **共享前缀缓存命中率** | `50.0%`（云端自动计费折算） | `14.2%`（50 模板随机抖动驱逐） | `42.0%`（粗粒度按文件切分） | **`98.6%`（按 `Template_Hash` 严格聚类）** |
| **长度木桶空泡率** | `0.0%`（按 Token 计费） | `38.6%`（长短混跑槽位空置） | `24.5%` | **`4.2%`（按 `(L_in, L_out)` 窄桶对齐）** |
| **Spot 抢占重算浪费率** | `0.0%` | `0.0%`（使用高价 On-Demand） | `28.4%`（4h 分片中断重跑） | **`0.8%`（`60 秒 / 4,096 篇` Parquet 微片）** |
| **单卡有效吞吐（`tok/s/GPU`）** | 云端黑盒 | `6,450 tok/s/GPU` (`1.00×`) | `9,850 tok/s/GPU` (`1.53×`) | **`22,200 tok/s/GPU` (`3.44×` 吞吐跃升)** |
| **所需总 GPU 卡数（增量租用）** | `0`（全按量付费） | `360 张 H200`（需租 `360` 张按需） | `240 张 H200`（需租 `240` 张 Spot） | **`108 张 H200`（`32` 张免费回填 + 仅租 `76` 张 Spot）** |
| **夜间 `P99` 完工耗时（`12h` 红线）** | `21.80 小时` ❌（`18.5%` 违约） | `11.96 小时` ✅（擦边达标） | `15.40 小时` ❌（`14.2%` 违约） | **`11.40 小时` ✅（`99.95%` 准点率）** |
| **每百万 Token 综合成本（`$/1M Tok`）** | `$0.8200 / 1M` | `$0.1642 / 1M` | `$0.0354 / 1M` | **`$0.0119 / 1M`（比 Batch API 省 `98.55%`）** |
| **日均 / 年度总成本（TCO）** | `$82,000/天` · **`$2,993.0万/年`** | `$16,416/天` · **`$599.2万/年`** | `$3,540/天` · **`$129.2万/年`** | **`$1,190/天` · `$43.4万/年`（年省 `$2,949.6万`）** |

---

## 4. 架构师黄金手算公式（`100B Tokens/Night` 离线 Token 工厂定容三步法）

### 公式 1：12 小时批处理窗口集群目标总吞吐（$\text{TPS}_{\text{cluster}}$）
$$\text{TPS}_{\text{cluster}} = \frac{N_{\text{docs}} \times (L_{\text{in}} + L_{\text{out}})}{T_{\text{SLA\_sec}}} = \frac{50,000,000 \times (1,600 + 400)}{12 \times 3,600} = \frac{100,000,000,000}{43,200} \approx \mathbf{2,314,815\text{ tok/s}}\ (\mathbf{138.9\text{M TPM}})$$

### 公式 2：两级排序 + `TP=2 FP8` 下的单卡有效吞吐（$\text{TPS}_{\text{gpu,eff}}$）
$$\text{TPS}_{\text{gpu,eff}} = \text{TPS}_{\text{gpu,raw\_fp8}} \times \frac{1}{1 - \eta_{\text{prefix}} \cdot \frac{L_{\text{shared}}}{L_{\text{in}}} \cdot \alpha_{\text{prefill}}} \times (1 - \beta_{\text{length\_bubble}}) \times (1 - \omega_{\text{spot\_waste}})$$
- 代入 Option D 实测参数：$\eta_{\text{prefix}} = 98.6\%$，$L_{\text{shared}}/L_{\text{in}} = 800/1600 = 50\%$，$\beta_{\text{length\_bubble}} = 4.2\%$，$\omega_{\text{spot\_waste}} = 0.8\%$，得单卡有效吞吐 **`22,200 tok/s/GPU`**（双卡 `TP=2` 副本高达 **`44,400 tok/s`**，即 **`1.332M TPM/GPU`**）。

### 公式 3：扣除夜间闲时回填卡（$G_{\text{backfill}}$）后的增量 Spot 租卡数与单位 Token 成本
$$G_{\text{total}} = 2 \times \left\lceil \frac{\text{TPS}_{\text{cluster}} \times 1.035}{2 \times \text{TPS}_{\text{gpu,eff}}} \right\rceil = \mathbf{108\text{ GPUs}} \implies G_{\text{spot}} = \max(0, G_{\text{total}} - G_{\text{backfill}}) = 108 - 32 = \mathbf{76\text{ Spot GPUs}}$$
$$\text{Cost per 1M Tokens} = \frac{G_{\text{spot}} \times T_{\text{hours}} \times C_{\text{spot\_hr}} + C_{\text{storage\_sort}}}{100,000\text{M}} = \frac{76 \times 12 \times \$1.18 + \$113.9}{100,000} = \mathbf{\$0.0119\ /\ 1M\text{ Tokens}}$$

---

## 5. 生产落地核对清单（Pre-Production Checklist）

- [ ] **禁止离线批处理沿用在线 `TP=8` 配置**：对 `70B FP8` 模型，强制采用 `TP=2`（`H200 141GB`）或 `TP=4`（`H100 80GB`），将 `max_num_seqs` 调大至 `512`、`max_num_batched_tokens` 设为 `16,384–32,768`，充分吃满 Tensor Core 矩阵算力。
- [ ] **上游 Spark/Ray 两级预排序门禁**：在写入推理分片队列前，必须执行 `ORDER BY template_hash, ROUND(char_length / 512)`，确保每个 `4,096` 文档微片内部共享同一系统提示词且输入长度方差 `<15%`。
- [ ] **`60 秒` 幂等 Parquet 微片与 `SIGTERM` 优雅捕获**：每个微片大小严格控制在单副本 `45–75 秒` 完成区间；捕获 Spot 回收信号后立即阻断新请求并完成当前微片刷盘。
- [ ] **白天在线集群回填（Backfill）的早高峰硬隔离**：配置 CronHPA / Kueue 抢占策略，在早高峰前 `30 分钟`（如 `07:30`）强制排空回填节点并预热在线业务 Prefix Cache。
