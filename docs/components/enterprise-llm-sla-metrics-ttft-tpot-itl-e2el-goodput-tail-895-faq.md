# 企业级大模型用户核心评估参数（`TTFT / TPOT / ITL / E2EL / Goodput / $/1M Effective Tokens`）数学关系、`P50/P90/P99` 长尾抖动根因诊断与流式帧控精算指南（`#895`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-895-faq.en.md`)](enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-895-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#510` 里程碑)**: **[打开 TTFT/TPOT/ITL/Goodput 逐词波形诊断与流式帧控 H5 沙盘](../h5/llm-sla-metrics-ttft-tpot-itl-goodput-895-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-895-sizer.html](../reports/enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-895-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-895-cards.html](../reports/enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-895-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [PD 分离与跨机 KV RDMA (`#890`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq.md) · [三道水位线 GPU Sizer 与 PTU (`#893`)](enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-faq.md) · [云/自建 TCO 与五大网关 (`#894`)](enterprise-ai-platform-paygo-ptu-k8s-gateway-breakthrough-radar-894-faq.md)

![Enterprise LLM SLA Metrics TTFT/TPOT/ITL/Goodput & P99 Tail Jitter Summary](../../assets/svg/enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-895-faq-summary.svg)

---

## 📌 核心结论速览（Executive Summary）

生产压测中最隐蔽的“假达标”陷阱是：**监控大盘显示单请求平均 `TPOT = 12.6 ms`（看似每秒流畅输出 79 个词），但真实用户在浏览器或语音通话中却频繁遭遇长达 `300–600 ms` 的顿挫卡死！**
面向 Cloud & AI Solution Architect，本篇彻底讲透 **六大核心评估指标的严密数学关系、为什么单请求均值 `TPOT` 会掩盖逐词 `P99 ITL` 卡顿、揪出造成长尾抖动的四大真凶，以及如何用 `Goodput`（有效达标吞吐）替代盲目堆卡**：

1. **`TPOT`（请求级平均步耗）vs. `ITL`（逐词步间延迟）的本质区别**：
   - **$\text{TPOT} = \frac{\text{E2EL} - \text{TTFT}}{S_{\text{out}} - 1}$** 是把一条请求内部所有生成步耗时**先求平均**；哪怕第 50 个词因为同卡插入 Prefill 或网关缓存被卡住 `480 ms`，被 `512` 个词一平均，每词只增加了 `<1 ms`，在 `P99 TPOT` 报表上完全隐形！
   - **$\text{ITL}_i = t_i - t_{i-1}$** 是对全集群所有请求产出的**每一个 Token 间隔直接取分位数（`P50 / P90 / P99 ITL`）**。只有盯紧客户端侧实测 **`P99 ITL ≤ 18–25 ms`**，才能真正代表用户肉眼感知的流式顺滑度。
2. **吞掉流式顺滑度的“四大长尾黑手”与根治处方**：
   - **黑手 ①（`+480 ms` 假死）：Nginx/网关开启 `proxy_buffering 4KB` + `Gzip` 攒够 48 个词才一次性刷包** $\rightarrow$ 强制配置 `X-Accel-Buffering: no`、`TCP_NODELAY` 与 **`25 ms / 3-Token` 自适应帧控**；
   - **黑手 ②（`+320 ms` 尖刺）：HBM KV 打满 98% 触发在途请求抢占（Preemption）与重算** $\rightarrow$ 强制设置 **`85%` HBM 准入反压门禁**；
   - **黑手 ③（`+42 ms` 周期性卡顿）：同池混部 Chunked Prefill 穿插抢占 Decode 步** $\rightarrow$ 启用 **`#890` PD 分离**；
   - **黑手 ④（`+18 ms` 抖动）：Python 主线程 GIL 同步分词/Detokenize 阻塞事件循环** $\rightarrow$ 启用 **vLLM V1 / SGLang 零 GIL 独立进程异步 Detokenizer**。
3. **500 QPS @ 8K/512 生产基准收益**：四管齐下后，客户端感知 **`P99 ITL` 从 `84.0 ms`（伴随 `520 ms` 攒块顿挫）压降至 `13.4 ms`（提速 `6.27×`）**，双 SLA 有效达标率 **`Goodput` 从 `54.0%` 跃升至 `99.6%`**，单百万达标 Token 真实成本从 `$0.068/1M` 降至 **`$0.024/1M`（降本 `2.83×`）**，集群规模从为抗抖动盲目堆砌的 `80× H200` 压降至 **`32× H200`（省卡 `-60.0%`，3 年净省 `$3.46M`）**。

| 核心评估指标（`500 QPS` · `8K In / 512 Out` · `SLA: TTFT ≤ 450ms, ITL ≤ 18ms`） | ⛔ 反模式：混部 + `98%` HBM 水位 + 默认网关 `4KB` 缓冲 + 主线程分词 | ⚠️ 仅做引擎调优（未关反向代理缓冲与未切 PD） | ✅ 全链路根治：`PD 分离 + 85% 准入 + 零 GIL 异步分词 + 25ms/3-Tok 帧控 + 断连早停` | 架构师决策收益 |
| :--- | :--- | :--- | :--- | :--- |
| **首字延迟 `P50 / P90 / P99 TTFT`** | `380 / 820 / 1,540 ms` | `240 / 410 / 620 ms` | **`165 / 245 / 320 ms`（100% 满足 `≤450ms` SLA）** | **P99 TTFT 提速 `4.81×`** |
| **请求均值 `P99 TPOT` vs. 真实逐词 `P99 ITL`** | `TPOT 14.2ms`（假正常）<br/>**`客户端 P99 ITL = 520.0 ms`（严重卡顿！）** | `TPOT 12.8ms`<br/>`服务端 P99 ITL = 84.0 ms` | **`P99 TPOT = 11.8 ms` · `客户端 P99 ITL = 13.4 ms`** | **真实流式顺滑度提升 `6.27×–38.8×`** |
| **双 SLA 达标率 `Goodput`** | **`54.0%`**（近一半算力浪费在违约废单上） | `78.5%` | **`99.6%`（含客户端断连 `<5ms` 立即终止生成回收 `11%` 算力）** | **`+45.6 pts` 有效产出率** |
| **每百万“达标 Token”真实成本与总卡数** | `$0.068 / 1M`（需 **`80× H200` = `$5.76M`**） | `$0.042 / 1M`（`56× H200`） | **`$0.024 / 1M`（仅需 `32× H200` = `$2.30M`）** | **省 `48` 张 H200（`-60.0%` / `-$3.46M`）** |

---

## Q1：TTFT、TPOT、ITL、E2EL、Goodput 与 `$/1M Effective Tokens` 之间的数学公式怎么串起来？

### 一、六大黄金指标全链路数学定义

```mermaid
flowchart LR
    T0["t_0: 客户端发起 HTTP/gRPC 请求"] -->|"网关鉴权 + 排队 + Prefill 前向 + 首词采样"| T1["t_1: 收到第 1 个 Token<br/>TTFT = t_1 - t_0"]
    T1 -->|"ITL_2 = t_2 - t_1"| T2["t_2: 第 2 个 Token"]
    T2 -->|"逐词流式推送 (共 S_out - 1 步)"| TN["t_{S_out}: 收到末词 EOS<br/>E2EL = t_{S_out} - t_0"]
    TN --> GP["双 SLA 判定门禁 (Goodput):<br/>若 TTFT ≤ SLA_1 且 P99(ITL) ≤ SLA_2<br/>➔ 计入有效达标吞吐 Goodput!"]
```

1. **首字延迟（Time to First Token, `TTFT`）**：
   $$\text{TTFT} = T_{\text{gateway}} + T_{\text{queue}} + T_{\text{prefill}}\big(S_{\text{in}}(1 - r_{\text{hit}})\big) + T_{\text{KV\_xfer}}$$
2. **逐词步间延迟（Inter-Token Latency, `ITL`）与单请求均值（`TPOT`）**：
   $$\text{ITL}_i = t_i - t_{i-1} \quad (i = 2, \dots, S_{\text{out}}), \qquad \text{TPOT} = \frac{1}{S_{\text{out}} - 1} \sum_{i=2}^{S_{\text{out}}} \text{ITL}_i = \frac{\text{E2EL} - \text{TTFT}}{S_{\text{out}} - 1}$$
   - **关键关系**：对任意请求，其均值永远满足 $\text{TPOT} = \mathbb{E}[\text{ITL}_i]$，但 **$\text{P99}(\text{ITL}_i) \gg \text{P99}(\text{TPOT})$**！
3. **端到端总延迟（End-to-End Latency, `E2EL`）**：
   $$\text{E2EL} = \text{TTFT} + (S_{\text{out}} - 1) \times \text{TPOT} \approx \text{TTFT} + S_{\text{out}} \times \text{TPOT}$$
4. **有效达标吞吐（`Goodput`）与单百万达标 Token 真实成本（`$/1M Effective Tokens`）**：
   - 如果集群每秒吐出 `250,000 tok/s`（原始 `TPS`），但其中 `46%` 的请求因为 `TTFT > 450ms` 或中途卡顿被用户关掉网页/超时报错（$\text{Goodput\%} = 54\%$），那么**你为那 `46%` 废单付出的电费和 GPU 折旧全部打了水漂**！
   $$\text{Cost per 1M Effective Tokens} = \frac{\text{Cost per 1M Raw Tokens}}{\text{Goodput\%}}$$
   当 $\text{Goodput\%}$ 从 `54.0%` 提升至 `99.6%` 时，哪怕底层单卡原始转速不变，每百万**真正交付给满意用户的达标 Token 成本**直接下降 **`1.84×`**！

---

## Q2：为什么监控看 `P50` 一切正常，`P99 ITL` 却出现几百毫秒的毛刺？如何看图定界四大根因？

| 异常波形特征（逐 Token 延迟图谱） | 罪魁祸首（Root Cause） | 为什么会发生？（物理机理） | 一行配置 / 架构根治动作 |
| :--- | :--- | :--- | :--- |
| **每输出 `40–50` 个词才蹦出一大段字，中间间隔 `450–600 ms` 为 `0`** | **反向代理 `proxy_buffering 4KB` / `Gzip` / `Nagle 40ms`** | 引擎每 `12 ms` 吐 1 个 SSE 事件（约 `80 Bytes`），但外层 Nginx/ALB 默认攒满 `4 KB` 缓冲区（约 `48` 个词 $\times 12\text{ms} = 576\text{ms}$）才向公网发包！ | 响应头加 `X-Accel-Buffering: no`、`Cache-Control: no-transform`，开启 `TCP_NODELAY`，网关配 **`25ms / 3-Token` 帧控** |
| **生成到一半突然卡死 `250–400 ms`，随后恢复** | **HBM KV 显存满载触发 `Preemption`（换出/重算）** | 并发请求持续吐词撑满 `98%` HBM，调度器被迫暂停（Evict）某条在途请求，等腾出空间后再重算整条序列 Prefill | 将最大并发 KV 水位门禁锁在 **`85%`**，并在多轮工具等待期启用 `<EOS_TOOL>` Host DDR5 异步换出 |
| **每隔 `100–200 ms` 规律性出现一次 `+35–55 ms` 凸起** | **同池混部 `Chunked Prefill` 穿插抢占** | 新到达的长 Prompt 分块（`2,048` 词）与在途 Decode 打包进同一个 Step，把原本 `12 ms` 的步耗时撑大到 `54 ms` | `≥16 GPU` 集群切换为 **`#890` PD 分离架构**，让 Decode 池 100% 独占 HBM 带宽 |
| **所有词普遍带有 `+10–20 ms` 随机毛刺** | **Python 主进程 GIL 同步分词/JSON 序列化阻塞** | 高并发下主线程同时做 Tokenizer 编码、HTTP 收发与 GPU Kernel 发射，GIL 锁争抢导致 GPU 出现气泡 | 升级 **vLLM V1 / SGLang 多进程架构**（Tokenizer / Scheduler / GPU Worker 物理隔离进程 + `CUDA Graph`） |

---

## ✅ 生产落地核对清单（SA Production Readiness Checklist）

- [ ] **双端埋点监控**：在服务端（vLLM/SGLang Prometheus）与客户端 SDK 同时采集 `P50 / P90 / P99 TTFT` 与 **`P99 ITL`**；若客户端 `P99 ITL` 比服务端高 `>15 ms`，100% 是中间网关/CDN 开启了响应缓冲；
- [ ] **网关开启 `25 ms / 3-Token` 自适应流式帧控**：每攒够 `3` 个 Token 或满 `25 ms` 立即 Flush 一次（契合人眼 `40 Hz` 刷新率），既保持 `P99 ITL ≤ 26 ms` 丝滑体感，又将全网每秒小包系统调用削减 **`-66.7%`**；
- [ ] **开启客户端断连 `<5 ms` 立即中止生成（Abort on Disconnect）**：当用户在 IDE 敲下一个键或关闭网页断开 SSE 连接时，网关立即透传 `Cancel` 信号释放 GPU KV 槽位，白捡回 **`10%–18%`** 被浪费的算力。
