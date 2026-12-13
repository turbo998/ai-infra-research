# 企业级大模型压测验收、容量摸底与灰度回放方法论（`AIPerf / GenAI-Perf / GuideLLM`）：识破“三大注水压测陷阱”、开环泊松到达（`Poisson QPS`）与 `Goodput` 帕累托拐点精算指南（`#929`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-llm-benchmarking-aiperf-guidellm-poisson-goodput-pareto-929-faq.en.md`)](enterprise-llm-benchmarking-aiperf-guidellm-poisson-goodput-pareto-929-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#544`)**: **[打开 AIPerf / GuideLLM 压测防坑、泊松排队公式与 Goodput 帕累托拐点 H5 沙盘](../h5/llm-benchmarking-aiperf-guidellm-pareto-929-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-llm-benchmarking-aiperf-guidellm-poisson-goodput-pareto-929-sizer.html](../reports/enterprise-llm-benchmarking-aiperf-guidellm-poisson-goodput-pareto-929-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-llm-benchmarking-aiperf-guidellm-poisson-goodput-pareto-929-cards.html](../reports/enterprise-llm-benchmarking-aiperf-guidellm-poisson-goodput-pareto-929-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [TPM/TPS 与 Goodput 指标体系 (`#915`)](enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-faq.md) · [三道水位线算卡 (`#914`)](enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq.md)

![Enterprise LLM Benchmarking AIPerf GuideLLM & Goodput Pareto Summary](../../assets/svg/enterprise-llm-benchmarking-aiperf-guidellm-poisson-goodput-pareto-929-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟识破厂商“注水压测报告”）

为什么在 PoC 阶段，供应商跑出的推理压测报告写着“单卡吞吐高达 `3,400 tok/s`、`TTFT = 80 ms`”，可一旦切入企业真实线上流量，集群立刻出现 **`P99 TTFT > 2.6 秒`、达标率（`Goodput`）跌至 `41.2%`**，被迫紧急追加一倍预算补买显卡？因为绝大多数不合格的压测都踩了 **“三大注水压测陷阱（Vanity Benchmark Traps）”**：

1. **识破“三大注水压测陷阱”**：
   - **陷阱 ①：用同一段固定文本（Repeated Dummy Prompt）压测 ➔ 意外触发 `100%` Prefix Cache 假命中！**
     - 压测人员用 `wrk / locust` 循环发送完全相同的请求，导致 `vLLM / SGLang` 的自动前缀缓存从第 2 个请求起 **`100%` 跳过 Prefill 矩阵计算**！测出来的根本不是算力吞吐，而是内存指针拷贝速度（虚高 `4×–6×`）！
     - **架构师门禁**：压测必须为每个请求的非共享区域注入唯一随机盐（UUID Salt），精确按真实业务比例（如 `--prefix-len 3072 --input-len 4096`，即固定 `75%` 命中率）建模！
   - **陷阱 ②：用“闭环固定并发（Closed-Loop Fixed Concurrency，如 `B=64`）”代替“开环泊松到达（Open-Loop Poisson QPS）”！**
     - 闭环压测是“前一个请求返回了才发下一个”，当服务器变慢时客户端自动减速，永远测不出真实线上用户随机同时点击造成的 **泊松微突发排队（Poisson Micro-Burst Queueing）**！
   - **陷阱 ③：用“全员整齐划一的 `128 in / 128 out` 均匀定长”代替“真实对数正态长尾分布（Log-Normal Distribution）”！**
     - 根据排队论 **Pollaczek-Khinchine 公式**，平均排队等待时长与服务时间方差系数 $CV_s^2 = \sigma_s^2 / \mu_s^2$ 成正比：
       $$W_q = \frac{\rho}{1 - \rho} \cdot \frac{1 + CV_s^2}{2} \cdot \mathbb{E}[S]$$
       定长请求的方差 $CV_s^2 = 0$；而真实企业流量包含 `32K` 长文，方差 $CV_s^2 \approx 3.2$，**同利用率下的真实排队延迟是定长压测的 `(1 + 3.2) / 1 = 4.2 倍`！**
2. **用 `AIPerf / GuideLLM` 测绘 `Throughput-Latency` 帕累托曲线，锁定 `ρ = 82%` 黄金拐点（Knee Point）**：
   - 当负载率从 `82%` 硬推到 `95%` 时，裸吞吐仅增加 `+8%`，但排队延迟暴涨 `4.8×` 导致 SLA 达标 **Goodput 从 `99.6%` 崩塌至 `41.2%`**；
   - 按 `AIPerf / GuideLLM` 开环泊松 + 真实长尾分布的 **`82%` Goodput 帕累托拐点** 验收定容，稳守 `P99 TTFT = 380 ms`、`P99 ITL = 12.2 ms`、`99.6% Goodput`，避免上线翻车后的恐慌性超配，将集群稳定在 **`28× H200`（`$2.02M`，比盲目救火扩至 `64× H200` 净省 `$2.59M / -56.2%`）**！

| 评估维度 | ⛔ 厂商“注水压测”（闭环定长 + 重复 Prompt） | ⚠️ 盲目追求 `95%+` 极限满载压测 | ✅ **`AIPerf / GuideLLM` 开环泊松 + 对数正态 + `82%` Goodput 拐点** | 架构师验收结论 |
| :--- | :--- | :--- | :--- | :--- |
| **到达模型 & 长度分布** | 闭环固定并发 `B=64` · 均匀 `128/128` | 开环但未控 `CV^2` 长尾 | **开环泊松 `Poisson(λ)` · 对数正态分布 (`CV^2=3.2`) + 精确 `75%` 前缀盐** | **100% 还原真实生产微突发** |
| **压测报告吞吐 vs. 真实线上达标 Goodput** | 虚报 `3,400 tok/s`（上线仅 **`41.2%` 达标**） | 裸吞吐高但 **`58.8%` 请求超时违约** | **实打实 `2,180 tok/s/GPU` 有效吞吐（线上达标率 `99.6%`）** | **所测即所得，零上线事故** |
| **线上实测 `P99 TTFT` / `P99 ITL`** | 上线后飙至 `2,650 ms` / `68 ms` | `2,650 ms` / `68 ms` | **`380 ms` / `12.2 ms`（稳守 SLA 红线）** | **尾延迟压缩 `6.97×`** |
| **集群规模与 3 年总 TCO** | 上线翻车紧急补卡至 `64× H200` (`$4.61M`) | `64× H200` (`$4.61M`) | **`28× H200`（`$2.02M` 精准定容）** | **3 年净省 `$2.59M (-56.2%)`** |

---

## 🏗️ 二、四大标准压测工具对比与 Goodput 帕累托拐点测绘流程

```mermaid
flowchart TB
    Trace["Step 1: 从企业 AI Gateway 导出脱敏 Token 长度日志<br/>仅保留每条请求的 (时间戳 Δt, S_in, S_out, Shared_Prefix_Len)"] --> Tool

    subgraph Tool["Step 2: 选用支持开环泊松与 Goodput 的标准压测工具"]
        T1["NVIDIA AIPerf / GenAI-Perf: 官方标准，原生输出 Open-Loop Poisson 与 Goodput"]
        T2["GuideLLM: 自动扫描 QPS 梯度 (Sweep)，一键绘制 SLA Pareto 拐点报告"]
        T3["vllm bench serve: 指定 --request-rate <QPS> --dataset-name random (带唯一随机盐)"]
    end

    Tool --> Knee["Step 3: 绘制 Throughput vs. P99 TTFT/ITL 帕累托曲线<br/>找到 Goodput (TTFT<=800ms & ITL<=18ms) 峰值拐点 (ρ ≈ 80%–84%)<br/>作为单副本额定容量写入 KEDA 自动扩缩容阈值!"]
```

---

## ✅ 三、生产落地核对清单（SA Pre-Production Checklist）

- [ ] **验收评审一票否决项**：凡是未加随机盐（触发 `100%` 假 Prefix 命中）、只测闭环固定并发（无 `--request-rate` 泊松到达）、或只测 `128/128` 均匀短文本的压测报告，一律打回重测；
- [ ] **强制使用 `AIPerf / GenAI-Perf` 或 `GuideLLM` 扫描 `5–10` 个 QPS 梯度点**，必须绘制 **`Goodput vs. QPS` 曲线** 并在拐点（通常为极限吞吐的 `80%–84%`）处锁定单卡额定容量。
