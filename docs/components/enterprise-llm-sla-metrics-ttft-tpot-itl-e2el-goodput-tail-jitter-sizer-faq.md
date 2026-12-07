# 企业级大模型用户评估指标体系（TTFT / TPOT / ITL / E2EL / Goodput / $/1M Effective Tokens）、P50/P90/P99 长尾抖动根因诊断与 SLA 熔断容量精算指南（#841）

> **核心结论（3 分钟速读版）**：在验收 **`500 QPS` 企业大模型在线服务（平均输入 `8,192` Tokens、输出 `512` Tokens）** 时，最隐蔽的“假达标”陷阱是**“用单请求平均 `TPOT`（如 `P50 = 12.5ms, P99 = 19.8ms`）代替逐 Token 步间间隔 `ITL`（Inter-Token Latency）做 SLA 考核”**——因为 1 次 `320ms` 的 KV 显存抢占重算或 `48ms` 的同卡 Prefill 穿插卡顿，被平摊到 511 个输出 Token 后仅使单请求均值 `TPOT` 微增 `+0.6ms`，但在真实逐词间隔统计下 **`P99 ITL` 已经飙升至 `82.0 ms`（超出 `<15ms` 流畅红线 `5.47×`）**，导致实时语音断流爆音、IDE 补全超时取消，真实达标有效吞吐（`SLA Goodput`）暴跌至 **`54.0%`**，每百万有效达标 Token 成本高达 **`$0.068`**，迫使企业盲目堆砌 **`80× H200`（3 年 TCO `$5.76M`）**。通过实施 **四层 P99 长尾抖动根治与 Goodput 驱动定容架构**：① **多进程零 GIL 异步引擎循环（`vLLM V1 / SGLang`：将 Rust 分词、Detokenizer 与 SSE 网络回包剥离到独立 CPU 核，消除 `+18ms` Python GC/GIL 停顿，主调度器抖动 `<0.8ms`）**；② **`85%` HBM 准入水线门禁 + Host Pinned DDR5 异步换出（彻底清零 `+320ms` 中途 KV 驱逐重算事件，`0` 次抢占/小时）**；③ **PD 分离消除 `+48ms` Prefill 穿插阻塞**；④ **客户端超时/取消流早停熔断（Deadline-Aware Early Shedding）**，可将逐词 **`P99 ITL` 压缩 `6.12×`（`82.0 → 13.4 ms`）**，`P99 TTFT` 压至 **`245 ms`**，SLA Goodput 从 `54.0%` 跃升至 **`99.6%`（`+45.6 pts`，有效成本降至 `$0.024 / 1M`）**，集群规模从 `80× H200` 缩减至 **`32× H200`（`-60.0%`，3 年净省 `$3.46M`）**。

![企业级大模型核心评估指标 TTFT/TPOT/ITL/E2EL/Goodput 数学关系与 P99 长尾抖动根因诊断图](../../assets/svg/enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-jitter-sizer-faq-summary.svg)

---

## 一、核心结论卡片：六大核心评估指标精确数学定义与陷阱对比（Architect's Metric Dictionary）

| 指标名称 | 精确数学公式 | 衡量什么用户体验？ | 常见统计口径陷阱（为什么报表好看但用户骂娘？） | 生产 SLA 红线（对话/语音/代码） |
| :--- | :--- | :--- | :--- | :--- |
| **TTFT（首字延迟）** | $t_{\text{token\_1}} - t_{\text{request\_arrived}}$ | 用户按下回车到看见第 1 个字弹出的等待感 | 只测引擎内 Kernel 耗时，漏算网关排队、WAF/护栏与 Tokenizer 时间 | 代码 `≤80ms` · 语音 `≤280ms` · 对话 `≤400ms` |
| **ITL（逐词步间延迟）** | $\text{ITL}_k = t_k - t_{k-1} \;(k=2..S_{\text{out}})$ | **流式打字机/语音合成是否出现中途一卡一顿** | **被请求级均值 `TPOT` 掩盖！** 必须对全批全部 $N \times (S_{\text{out}}-1)$ 个间隔取 `P99` | 代码 `≤8ms` · 语音 `≤12ms` · 对话 `≤15ms` |
| **TPOT（单请求均值步耗时）** | $\frac{\text{E2EL} - \text{TTFT}}{S_{\text{out}} - 1} = \frac{1}{S_{\text{out}}-1}\sum \text{ITL}_k$ | 单请求整体生成快慢（倒数即单流 `TPS`） | **一次 `320ms` 严重卡顿被除以 511 个词后仅 `+0.6ms`，完全看不出卡壳！** | 仅作容量辅助参考，不可单独替代 `P99 ITL` |
| **E2EL（端到端总耗时）** | $\text{TTFT} + (S_{\text{out}} - 1) \times \text{TPOT}$ | 完整拿到整篇回答或 JSON 结构的总时长 | 忽略 $S_{\text{out}}$ 分布偏态（如 `<think>` 长思维链拉长 9× E2EL 引发并发爆炸） | 由业务超时阈值决定（同步 API 通常 `≤10–30s`） |
| **Goodput（有效达标吞吐）** | $\frac{\text{RPS}_{\text{TTFT}\le\text{SLA} \;\land\; \text{P99\_ITL}\le\text{SLA}}}{\text{RPS}_{\text{total}}}$ | **真正满足 SLA 契约、能向客户交付的有效产能** | 厂商 Benchmark 常关掉 SLA 阈值跑 `Batch=512` 刷高裸 Throughput | **生产集群必须保证峰值 `Goodput ≥ 99.0%`** |
| **$/1M Effective Tokens** | $\frac{\text{Hourly\_Cluster\_Cost}}{\text{Raw\_Tokens/hr} \times \text{Goodput}\%}$ | **考虑违约重发与废流后的真实单百万 Token 成本** | 当 Goodput 跌至 `54%` 时，真实有效 Token 成本比标称值暗中暴涨 **`1.85×`**！ | 企业自建目标 **`≤ $0.024–$0.035 / 1M`** |

---

## 二、灵魂拷问 Q&A（Cloud & AI Solution Architect 排障与选型必答）

### Q1：为什么压测报告上 `P50 TPOT = 12.5ms`、`P99 TPOT = 19.8ms` 看起来全都合格，但上线后语音客服频繁爆音、前端打字机每隔几秒就死机卡顿一下？
* **数学真相：`P99(Request-Mean TPOT)` 与 `P99(Token-Level ITL)` 相差 4 倍以上！**
  - 假设 1 条请求输出 `512` 个 Token（共 `511` 个间隔）：其中 `509` 个间隔都是丝滑的 `11.0 ms`，但中途遇到了 **1 次 `320 ms` 的 HBM KV 块不足触发 Preemption 重算** 和 **1 次 `48 ms` 的同卡 Chunked Prefill 穿插**；
  - 计算该请求的 **均值 `TPOT`**：$(509 \times 11 + 320 + 48) / 511 = \mathbf{11.67\text{ ms}}$——在 `TPOT` 监控面板上它被判定为“满分优秀”！
  - 但在前端用户的肉眼和 WebRTC 语音播放器里，那 **1 次 `320 ms` 的断流直接导致音频缓冲区彻底欠载（Underrun）断音**！因此架构师在制定验收标准时，必须强制要求同时采集 **请求级 `P99 TTFT`** 与 **全样本间隔级 `P99 ITL`**。

### Q2：线上 `P99 ITL` 出现 `50ms–300ms` 尖峰毛刺时，如何按“四步排除法”快速定位根因并根治？
1. **第一步查 `vllm:num_preemptions_total`（根治 `+320ms` 断崖毛刺）**：若大于 0，说明并发请求的活跃 KV 撑满 HBM 触发了同步驱逐与重算。**解法**：将 `max_num_seqs` 与网关队列水位联动，严格守住 `85%` HBM 准入线，并开启 `<EOS_TOOL>` / 长会话向 Host Pinned DDR5 异步换出（`0` 次同步重算）。
2. **第二步查同卡是否混跑长 Prompt Prefill（根治 `+48ms` 周期性锯齿毛刺）**：只要输入 `>4K` 且未做 PD 分离，每次插入 Prefill Chunk 必然拉高同批次 Decode 的 `ITL`。**解法**：启用 **PD 分离** 将长 Prefill 彻底剥离出 Decode 池。
3. **第三步查主进程 Python GIL / GC 与同步 Detokenizer（根治 `+18ms` 随机毛刺）**：早期单进程推理框架在主循环里做 UTF-8 解码、正则过滤和 JSON 序列化，每次 Python 分代 GC 都会停顿 GPU Kernel 下发。**解法**：升级至 **`vLLM V1 / SGLang` 多进程零 GIL 架构**（独立 ZeroMQ/IPC 进程跑 Rust `tokenizers` 与异步流式发包，主 GPU 调度循环抖动 `<0.8ms`）。
4. **第四步开启客户端断连与超时早停（Deadline-Aware Early Shedding）**：用户在 IDE 里已经按了下一个键或关闭了网页，立即通过 HTTP/2 `RST_STREAM` 通知推理引擎在当前 Step 释放该请求的 KV Block，杜绝“替已离开的用户继续空烧 500 个输出词”。

---

## 三、配套交互式学习与精算工具（Interactive Lab & Sizers）

- 📱 **第 456 座交互式 H5 精读实验室（含 Request-Mean TPOT vs Token-Level ITL 毛刺对比 SVG 图 + 四大长尾抖动开关 + Goodput 成本计算器）**：[用户核心评估指标与 P99 长尾抖动诊断沙盘（`docs/h5/llm-sla-metrics-ttft-tpot-itl-goodput-tail-lab.html`）](../h5/llm-sla-metrics-ttft-tpot-itl-goodput-tail-lab.html)
- 🧮 **独立生产级 HTML 容量精算器**：[LLM SLA Metrics & Goodput Sizer（`docs/reports/enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-jitter-sizer.html`）](../reports/enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-jitter-sizer.html)
- 📊 **7-Card 4:5 架构测评简报**：[7-Card Visual Deck（`docs/reports/enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-jitter-sizer-cards.html`）](../reports/enterprise-llm-sla-metrics-ttft-tpot-itl-e2el-goodput-tail-jitter-sizer-cards.html)
- 🐍 **可复现 Python 精算模型**：[`experiments/enterprise_llm_sla_metrics_ttft_tpot_itl_e2el_goodput_tail_jitter_sizer/run.py`](../../experiments/enterprise_llm_sla_metrics_ttft_tpot_itl_e2el_goodput_tail_jitter_sizer/run.py)
