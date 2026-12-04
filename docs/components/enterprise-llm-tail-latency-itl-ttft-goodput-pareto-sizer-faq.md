# 企业大模型用户核心评估参数体系（`TTFT / TPOT / ITL / E2EL / Goodput / $/1M`）、`P50/P90/P99` 长尾延迟根因诊断与五大业务场景 SLA 帕累托寻优指南（`#747`）

> **Language / 语言**: **简体中文** | [English](./enterprise-llm-tail-latency-itl-ttft-goodput-pareto-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/llm-tail-latency-itl-ttft-goodput-pareto-sizer-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-llm-tail-latency-itl-ttft-goodput-pareto-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-llm-tail-latency-itl-ttft-goodput-pareto-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_llm_tail_latency_itl_ttft_goodput_pareto_sizer/run.py)

![Enterprise LLM Tail Latency ITL/TTFT/Goodput Pareto & 5-Scenario SLA Summary](../../assets/svg/enterprise-llm-tail-latency-itl-ttft-goodput-pareto-sizer-faq-summary.svg)

---

## 📌 一、3 分钟核心结论卡片（Executive Summary for Cloud & AI Solution Architects）

在企业 AI 平台上线后的性能复盘中，最常见的生产事故是：**运维监控大盘显示“平均 `TTFT = 260 ms`、平均 `TPOT = 14.5 ms`、GPU 利用率 `92%`”，看似一切飘绿；但业务侧却大量投诉“实时语音客服每隔几秒就卡壳破音、IDE 代码补全频繁转圈超时”**。作为 Cloud & AI Solution Architect，必须彻底厘清六大核心评估指标的数学关系与 `P50/P90/P99` 长尾劣化机理：

1. **为什么“请求级平均 `TPOT`（`14.5 ms`）”会掩盖“Token 级步间 `P99 ITL`（`92.4 ms`）”的致命卡顿？**
   - **`TPOT`（Time Per Output Token）** 是单条请求生成完 $L_{\text{out}}$ 个词后的**请求内平均值**：$\text{TPOT}_{\text{req}} = \frac{\text{E2EL} - \text{TTFT}}{L_{\text{out}} - 1}$；
   - **`ITL`（Inter-Token Latency，步间延迟）** 是相邻两个输出 Token 之间的**逐词真实间隔** $\text{ITL}_k = t_k - t_{k-1}$。
   - 在同池混部（`Colocated Continuous Batching + Chunked Prefill`）下，假设某请求生成 `200` 个词，其中 `196` 步耗时仅 `12.0 ms`，但中途被同卡插入了 `4` 次长 Prompt Prefill 分块，每次导致步间卡顿 **`88.0 ms`**——此时该请求的平均 $\text{TPOT} = \frac{196 \times 12 + 4 \times 88}{200} = \mathbf{13.52\text{ ms}}$（看似极快！），但其 **`P98/P99 ITL` 高达 `88.0 ms`**，足以让实时语音 TTS 断流破音、前端打字机动画明显卡死！
2. **为什么盲目追求“单卡最大 `Raw TPS`（如把最大并发拉到 `B=128`、利用率拉到 `93%`）”会让真实合格成本反而暴涨 `2.68 倍`？**
   - 根据排队论 **Kingman 近似公式**，队列等待时间 $W_q \propto \frac{\rho}{1 - \rho} \cdot \frac{c_a^2 + c_s^2}{2}$：当集群负载率 $\rho$ 从 `75%` 推高到 `93%` 时，$\frac{\rho}{1-\rho}$ 因子从 `3.0` 暴涨至 **`13.3`（排队延迟翻 `4.4 倍`）**！
   - 同时满足首字与流式双 SLA（$\text{TTFT} \le \text{SLA}_1 \land \text{ITL/TPOT} \le \text{SLA}_2$）的有效吞吐比例（**`SLA Goodput`**）从 **`99.6%` 崩塌至 `31.5%`**，导致单百万达标 Token 的真实成本（`Effective $/1M Goodput Tokens`）从 `$0.053` 飙升至 **`$0.142 / 1M`（贵了 `2.68×`）**！
3. **破局黄金法则：通过“非对称 `PD 分离`（消除 ITL 毛刺）+ `Envoy GIE` 前缀亲和 + 锁定帕累托甜点（`B_max = 36`、KV 水位 `≤ 82%`、在线池 $\rho \le 76\%$）”**，在 `300 QPS` 集群上实现 **`P99 TTFT = 280 ms`、`P99 ITL = 14.8 ms`、`SLA Goodput = 99.6%`**，以 **`36× H200`（3 年 `$234.9万`）** 替代盲目堆卡或过载违约方案，**3 年净省 `$348.0万`（`-59.7%`）**！

```mermaid
flowchart LR
    Metrics["六大核心指标闭环\nE2EL = TTFT + Σ ITL_k\n= TTFT + (L_out-1)×TPOT\nRPS × E2EL = B_active"] --> Tail["四大 P99 长尾根因诊断\n① 混部 Prefill 抢占 -> P99 ITL 92ms\n② ρ>82% 排队非线性爆炸 -> P99 TTFT 2.4s\n③ KV>88% 触发踢出重算 -> E2EL 翻 3.8x\n④ 轮询网关冷穿透 -> 75% 重复 Prefill"]
    Tail --> Fix["帕累托甜点工程治理 (#747)\n• PD 分离消灭 Prefill-Decode 干扰\n• 锁死 B_max=36 · KV<=82% · ρ<=76%\n• 短请求优先 (SJF) + CoT 独立泳道"]
    Fix --> Win["生产级 SLA 完美闭环 (36× H200)\nP50/P90/P99 TTFT: 145 / 215 / 280ms\nP50/P90/P99 ITL: 11.2 / 13.1 / 14.8ms\nGoodput: 31.5% -> 99.6% · 省 $348.0万"]
```

---

## 🔍 二、架构师灵魂拷问 Q&A（指标数学定义、长尾诊断与五场景 SLA 基准）

### Q1：`TTFT`、`TPOT`、`ITL`、`E2EL`、`Goodput` 与 `$/1M Goodput Tokens` 六大核心指标的精确数学关系是什么？为什么必须同时看 `P50 / P90 / P99`？

| 核心指标名称与缩写 | 数学定义与计量单位 | 统计粒度（Request vs. Token） | `P50`（中位数）反映什么？ | `P90 / P99`（长尾分位）暴露什么故障？ |
| :--- | :--- | :---: | :--- | :--- |
| **1. `TTFT`**<br>*(Time To First Token)* | $$t_{\text{first\_token}} - t_{\text{request\_arrival}}$$ (`ms`) | **请求级 (`Request-Level`)**<br>每请求 1 个值 | 稳态命中 Prefix Cache 时的常规首字响应速度 | **排队积压（$\rho > 82\%$）、大 Prompt 冷缓存穿透、跨机 PD 阻塞** |
| **2. `TPOT`**<br>*(Time Per Output Token)* | $$\frac{\text{E2EL} - \text{TTFT}}{L_{\text{out}} - 1}$$ (`ms/tok`) | **请求级 (`Request-Level`)**<br>单请求全程平均步耗时 | 单用户平均生成流速度（$\text{TPS}_{\text{user}} = 1000/\text{TPOT}$） | 当整个请求期间持续处于高并发大 Batch 时整体变慢，但**会平滑掩盖偶发卡顿** |
| **3. `ITL`**<br>*(Inter-Token Latency)* | $$\text{ITL}_k = t_k - t_{k-1},\ k \in [2, L_{\text{out}}]$$ (`ms`) | **词元级 (`Token-Level`)**<br>每请求 $L_{\text{out}}-1$ 个值 | 正常 Decode 步耗时（由 HBM 带宽与模型大小决定） | **揪出混部 `Chunked Prefill` 插入、`All-to-All` 网络抖动、GC/Python 调度毛刺的唯一指标！** |
| **4. `E2EL`**<br>*(End-to-End Latency)* | $$\text{TTFT} + \sum_{k=2}^{L_{\text{out}}} \text{ITL}_k = \text{TTFT} + (L_{\text{out}}-1)\text{TPOT}$$ (`s`) | **请求级 (`Request-Level`)**<br>决定 `Little's Law` 驻留时长 | 常规任务完成总耗时与同步 API 返回时间 | **暴露长思维链 `<think>` 失控、KV 显存满载触发 `Preemption` 踢出重算** |
| **5. `SLA Goodput`**<br>*(有效达标吞吐)* | $$\text{TPS}_{\text{raw}} \times \Pr(\text{TTFT} \le S_1 \land \text{ITL}_{99} \le S_2)$$ (`tok/s`) | **集群级 (`Cluster-Level`)** | N/A | **衡量集群真正能交付给业务且不违约的黄金北极星指标** |
| **6. `Effective $/1M`**<br>*(单百万达标词成本)* | $$\frac{\text{Cluster\_Cost}_{\text{hour}}}{\text{Goodput}_{\text{tok/s}} \times 3600 / 10^6}$$ (`$/1M`) | **财务级 (`FinOps-Level`)** | N/A | 当 `Goodput%` 跌破 `50%` 时，真实单词成本比账面 `Raw $/1M` 翻倍甚至翻三倍 |

---

### Q2：五大典型企业 AI 业务场景（实时语音、代码补全、对话/RAG、深度推理、异步批处理）的 `P50 / P90 / P99` SLA 基准线分别是多少？

不同业务场景对用户感知的心理物理学边界截然不同，架构师严禁用同一套 SLA 模板生搬硬套：

#### 表 1：企业五大 AI 业务场景 `P50 / P90 / P99` 核心评估指标 SLA 基准与定容瓶颈表

| 业务场景 (`Scenario`) | 用户交互感知红线 | `TTFT` 基准 (`P50 / P90 / P99`) | `TPOT` 均值 vs. `P99 ITL` 基准 | `P99 E2EL` 基准 | 核心受限水位线与架构优化抓手 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. 实时全双工语音 (`Voice Agent`)** | 人类对话停顿容忍极限 `<300ms`；TTS 流式播放缓冲不能断流 | **`95 / 160 / ≤220 ms`** | `TPOT ≤ 12 ms`<br>**`P99 ITL ≤ 18 ms` ⚠️** | `≤ 2.5 s` *(短句)* | **严禁混部！** 必须独立 Decode 池或双脑 `Thinker-Talker`，严控 `P99 ITL` 防音频爆音 |
| **2. IDE 实时代码补全 (`Code FIM`)** | 程序员敲击键盘停顿 `150ms` 内必须弹出幽灵文本，否则被随手打断作废 | **`65 / 110 / ≤150 ms` ⚠️** | `TPOT ≤ 8 ms`<br>**`P99 ITL ≤ 12 ms`** | `≤ 0.85 s` (`64`词) | 采用 **`7B–14B FP8 + EAGLE-3 (TP=1/2)`** + 语法樹 Prefix Cache |
| **3. 企业知识库对话 (`RAG Chat`)** | 首字 `0.5s` 内响应，流式阅读速度需快于人类默读速度（`~15 tok/s`） | **`180 / 340 / ≤500 ms`** | `TPOT ≤ 16 ms`<br>**`P99 ITL ≤ 25 ms`** | `≤ 9.5 s` (`450`词) | **非对称 `PD 分离` + `Envoy GIE` 前缀亲和 (`>90%` 命中) + `MLA/GQA FP8`** |
| **4. 深度推理 / 自主 Agent (`Reasoning CoT`)** | 允许数秒首字思考，但长思维链（`2K–8K` 输出）必须高吞吐且不能撑爆 KV | `320 / 580 / ≤1,000 ms` | **`TPOT ≤ 14 ms` ⚠️**<br>`P99 ITL ≤ 30 ms` | **`≤ 35.0 s`** (`2.4K`词) | **受限于 `Little's Law` 在途并发 ($N_{\text{mem}}$) 与 $N_{\text{bw}}$**：必须开启 **`原生 MTP` + 独立 CoT 泳道 + 动态思考预算** |
| **5. 离线文档提取与评测 (`T+1 Batch`)** | 无人值守定时作业，只关心次日早上 8 点前全部跑完与单百万词最低成本 | `≤ 15,000 ms` *(无感)* | 无流式 `ITL` 要求 | `≤ 180 s / job` | **最大化 `Tokens/s/GPU`**：采用两级前缀长度排序 + 大 Batch (`B=96`) + **夜间 `<65%` KV 水位潮汐回填** |

---

### Q3：现场排障实战——当压测出现 `P99 TTFT` 或 `P99 ITL` 超标时，架构师如何用 4 步定界法在 5 分钟内锁定真凶？

1. **症状 A：`P50 TTFT = 160 ms` 很正常，但 `P99 TTFT = 2,480 ms`（长尾相差 `15 倍`！）**
   - **真凶 1（排队论 $\rho > 85\%$ 饱和 + 大请求队头阻塞 HoL Blocking）**：检查网关活跃队列深度。当利用率 $\rho = 91\%$ 时，$\frac{\rho}{1-\rho} = 10.1$，一旦前面排进 2 个 `32K` 未命中大文档请求，后续所有 `1K` 短请求在 FIFO 队列中被连带阻塞 `>2 秒`。**解法**：启用 **基于未命中增量长度的短作业优先调度（Token-Aware SJF）** + 将在线池稳态设计水位锁死在 **$\rho \le 76\%$**。
   - **真凶 2（轮询网关 Prefix Cache 冷穿透）**：多实例下 `Round-Robin` 导致 `75%` 请求未命中目标卡的 HBM 前缀缓存。**解法**：切换至 **`Envoy AI Gateway + K8s GIE EPP`** 前缀树感知路由（命中率升至 `91.8%`）。
2. **症状 B：单请求平均 `TPOT = 15.2 ms` 达标，但 `P99 ITL = 92.4 ms`（每隔几十个词顿挫一次）**
   - **真凶（同池混部 `Chunked Prefill` 周期性抢占）**：在混部引擎中，每当有新请求到达，调度器会把 `2,048` 词的 Prefill Chunk 与当前正在 Decode 的请求拼在同一个 Forward Pass 中执行，耗时从纯 Decode 的 `12 ms` 突增至 `92 ms`。**解法**：实施 **物理 `PD 分离`**（Prefill 池与 Decode 池彻底解耦）。
3. **症状 C：流式输出到一半突然卡住 `3~5 秒` 后才继续吐字（`P99 E2EL` 暴涨 `3.8 倍`）**
   - **真凶（`PagedAttention` HBM KV 水位触顶 `>95%` 触发 `Swap/Recompute Preemption`）**：并发会话同时吐长文导致物理 KV 块耗尽，引擎被迫将部分进行中请求的 KV 丢弃并回滚到队列头部重新 Prefill。**解法**：显存容量水位线严格除以 **`0.85`** 留足余量 + 配置 **`LMCache / Mooncake` Host Pinned DRAM L2 无感卸载**。

---

## 📊 三、`300 QPS` 企业生产集群四种运行水位与架构配置帕累托决算矩阵

| 评估维度 | 配置 1：混部过载压榨模式<br>(`32× H200` · `B=128` · $\rho=93\%$) | 配置 2：混部保守扩容模式<br>(`88× H200` · 同池跑满防排队) | 配置 3：基础 `PD 分离` 但大 Batch<br>(`36× H200` · `D池 B=96` 越过甜点) | 配置 4（`#747` 推荐）：`PD 分离` + 帕累托甜点<br>**(`36× H200` · `B=36` · $\rho=76\%$ · `GIE` + 分道)** |
| :--- | :---: | :---: | :---: | :---: |
| **单卡账面无约束 `Raw TPS`** | **`1,820 tok/s`** *(虚高假象)* | `740 tok/s` | `1,650 tok/s` | **`1,510 tok/s`（黄金帕累托甜点）** |
| **`TTFT` (`P50 / P90 / P99`)** | `380 / 1,120 / 2,480 ms` ❌ | `165 / 260 / 390 ms` ✅ | `155 / 230 / 310 ms` ✅ | **`145 / 215 / 280 ms` ✅** |
| **`TPOT` 均值 vs. `P99 ITL`** | `22.4 ms` / **`92.4 ms` ❌** | `14.8 ms` / **`58.6 ms` ❌** *(混部毛刺)* | `18.6 ms` / `24.5 ms` ❌ | **`12.4 ms` / `14.8 ms` ✅（丝滑无顿挫）** |
| **双 SLA 达标有效吞吐 (`Goodput%`)** | **`31.5%` ❌** *(68.5% 请求违约)* | `68.4%` ❌ *(ITL 毛刺违约)* | `74.2%` ⚠️ | **`99.6%` ✅ (`+68.1 pts`)** |
| **集群真实有效达标吞吐 (`Goodput TPS`)** | `18,345 tok/s` | `44,542 tok/s` | `44,104 tok/s` | **`54,142 tok/s`（比过载模式高 `2.95×`！）** |
| **3 年总拥有成本 (`3-Year TCO`)** | `$2,087,808` *(需赔付违约)* | `$5,741,472` | `$2,348,784` | **`$2,348,784`（比混部扩容净省 `$339.3万`）** |
| **单百万达标词真实成本 (`$/1M Goodput`)** | **`$0.142 / 1M` ❌** | `$0.161 / 1M` ❌ | `$0.066 / 1M` | **`$0.053 / 1M`（比过载压榨便宜 `2.68×`！）** |

---

## ✅ 四、生产落地核对清单（Pre-Production Checklist）

- [ ] **监控大盘强制拆分 `Request-Level Mean TPOT` 与 `Token-Level P99 ITL`**：凡实时语音、数字人、代码补全与流式对话场景，必须以 **`P99 ITL ≤ 15~25 ms`** 作为硬门禁。
- [ ] **将在线交互池稳态设计负载率锁死在 $\rho \in [0.70, 0.78]$，最大并发批次锁死在帕累托甜点 $B_{\text{max}} \in [32, 48]$**：利用夜间/离峰 `T+1` 异步批处理把全天综合算力利用率补齐至 `88%+`，严禁在早高峰把在线队列跑进 $\rho > 85\%$ 的排队论非线性死亡区。
- [ ] **为 `PagedAttention` 设置 `82%` 软限流与 `L2 Pinned DRAM` 异步换出**：彻底消灭 `KV Cache > 95%` 触发的 `Recomputation Preemption` 尾延迟雪崩。
