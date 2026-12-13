# 🏆 第 `530` 套交互式 H5 里程碑：企业大模型 `TPM / TPS / QPS / PTU` 精确换算、`Little's Law` 并发槽位推导与五大业务场景用户评估指标（`TTFT / TPOT / ITL / E2EL / Goodput / $/1M Tokens`）全解指南（`#915`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-faq.en.md`)](enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-faq.en.md)**
> 📱 **交互式 H5 精读页 (`🏆 #530 里程碑`)**: **[打开 TPM/TPS/PTU 换算、Little's Law 并发与五大场景 SLA 交互沙盘 H5](../h5/tpm-tps-ptu-littles-law-sla-915-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-sizer.html](../reports/enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-cards.html](../reports/enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [三道水位线算卡 (`#914`)](enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq.md) · [6 册 H5 精学馆第 1 & 2 册](../h5-academy/01-metrics-lifecycle.html)

![Enterprise TPM TPS PTU Conversion & Little's Law SLA Metrics Summary](../../assets/svg/enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟打通所有容量与指标公式）

在企业项目评审中，业务部门习惯报 **`DAU / 峰值 QPS`**，采购云服务（如 Azure OpenAI / 阿里云百炼）需要算 **`TPM` 与预留吞吐 `PTU`**，而基础设施团队买 GPU 卡需要看 **在途并发 `Batch` 与系统总 `TPS`**。一旦中间换算漏掉系数，就会导致少买 3 倍 PTU 触发大面积 `HTTP 429` 限流，或者漏乘 `Little's Law` 停留时间导致显存当场爆掉！

1. **一张公式表彻底厘清“三大 TPS / TPM 口径”与云端 `PTU` 折算**：
   - **① 单用户流生成速度（`Single-Stream TPS`）**：决定单个用户肉眼看到的打字快慢：
     $$\text{TPS}_{\text{stream}} = \frac{1000}{\text{TPOT (ms)}} \quad (\text{如 } \text{TPOT}=10\text{ ms} \iff \mathbf{100\text{ tok/s/user}})$$
   - **② 系统总吞吐率（`System Input / Output TPS & Cluster TPM`）**：决定整套集群每秒/每分钟吞吐多少 Token：
     $$\text{TPS}_{\text{sys\_in}} = \text{QPS} \times S_{\text{in}}, \quad \text{TPS}_{\text{sys\_out}} = \text{QPS} \times S_{\text{out}}$$
     $$\text{TPM}_{\text{in}} = 60 \times \text{QPS} \times S_{\text{in}}, \quad \text{TPM}_{\text{out}} = 60 \times \text{QPS} \times S_{\text{out}}, \quad \text{TPM}_{\text{total}} = \text{TPM}_{\text{in}} + \text{TPM}_{\text{out}}$$
   - **③ 云端预留吞吐 `PTU`（Provisioned Throughput Units）精确折算公式**：
     - **核心陷阱**：云厂商的 1 个 Output Token 消耗的硬件资源远大于 1 个 Input Token（因为 Decode 每次都要重读整份模型权重），因此在 PTU 配额核算中，**`1 Output Token = 3~4× 等效 Input Token`**，而命中 Prefix Cache 的输入可抵扣 **`50%–100%`**！
     $$\text{TPM}_{\text{PTU\_equiv}} = 60 \times \text{QPS} \times \left[ S_{\text{in}} \times (1 - 0.5 r_{\text{hit}}) + 4 \times S_{\text{out}} \right], \quad N_{\text{PTU}} = \left\lceil \frac{\text{TPM}_{\text{PTU\_equiv}}}{\text{TPM}_{\text{per\_PTU}}} \right\rceil$$

2. **用排队论 `Little's Law`（利特尔法则）从业务 `QPS` 推导 GPU 在途并发槽位 $B_{\text{active}}$**：
   - **千万别把 `QPS` 当成并发数 `Batch`**！一个请求从进入 GPU 到吐完最后一个词，在显存里驻留的总时长是端到端延迟 **$\text{E2EL}$**：
     $$\text{E2EL (s)} = \frac{\text{TTFT} + \text{TPOT} \times (S_{\text{out}} - 1)}{1000}, \quad \boxed{B_{\text{active}} = \text{QPS} \times \text{E2EL}}$$
   - **算例（`300 QPS @ 4,096 in / 512 out`）**：若 $\text{TTFT} = 220\text{ ms},\ \text{TPOT} = 10\text{ ms}$，则 $\text{E2EL} = 0.22 + 5.11 = \mathbf{5.33\text{ s}}$。此时 GPU 显存中必须同时容纳 **$B_{\text{active}} = 300 \times 5.33 = \mathbf{1,599\text{ 路活跃序列}}$**（绝不是 300 路！）！

3. **为什么必须用 `P99 ITL` 与 `Goodput`（有效达标吞吐）替代均值 `TPOT` 与裸吞吐？**
   - 当集群盲目压满至 `98%` 显存时，频繁的 Prefill 插队与 KV 抢占会让 `P99 ITL` 飙到 `95 ms`，导致达标率（`Goodput`）跌至 **`48.0%`**，每百万有效达标 Token 成本高达 **`$0.068/1M`**；
   - 通过 **`88%` 显存准入闸门 + PD 分离 + 断连废流毫秒级早停**，将 `Goodput` 推升至 **`99.6%`**，单百万有效 Token 成本降至 **`$0.024/1M`（削减 `-64.7%`）**，`300 QPS` 集群从 `72× H200`（`$5.18M`）压缩至 **`28× H200`（`$2.02M`，3 年净省 `$3.16M / -61.1%`）**！

---

## ⚖️ 二、五大典型业务场景 SLA 基准红线与 Little's Law 并发特征矩阵

| 业务场景类型 | 典型输入 / 输出 (`S_in / S_out`) | 首字延迟红线 (`P99 TTFT`) | 逐词间隔红线 (`P99 ITL`) | 单请求时长 (`E2EL`) | `100 QPS` 下在途并发 (`B_active`) | 架构师核心优化重心 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **① 实时语音客服 / 数字人** | `1,024 / 96` | **`<= 280 ms`** | **`<= 14 ms`** | `~1.2 s` | `120 路` | 极度严苛的 `TTFT`（开口延迟）；必选 **Thinker-Talker 双脑解耦 + Prefix Cache** |
| **② IDE 实时代码补全 (FIM)** | `2,048 / 32` | **`<= 90 ms`** | **`<= 6 ms`** | `~0.25 s` | **`25 路`（极轻）** | 极低延迟但废流率高；必选 **`50ms` 敲键防抖 + 小模型 `TP=1/2` + `PLD` 投机解码** |
| **③ 企业知识库 RAG / 对话** | `8,192 / 512` | **`<= 650 ms`** | **`<= 18 ms`** | `~6.5 s` | `650 路` | 输入远大于输出（`16:1`）；必选 **PD 分离 + KV 感知前缀路由 + `FP8 KV`** |
| **④ 深度推理模型 (`o1 / R1 CoT`)** | `2,048 / 4,096`（含 `<think>`） | `<= 1,500 ms` | **`<= 15 ms`** | **`~42.0 s`（极长！）** | **`4,200 路`（爆炸 `168×`！）** | 停留时间极长撑爆 KV 显存；必选 **DeepSeek `MLA` + 原生 `MTP` + 65/25/10 难度分流** |
| **⑤ 离线批处理 / 文档 ETL** | `16,384 / 1,024` | 宽松（`< 30 s`） | 无流式要求 | `~180 s` | 高吞吐打满 Batch | 不看单流延迟，只追求 **最高 `Tokens/s/GPU` 与最低 `$/1M Tokens`**（用夜间潮汐闲置卡跑） |

---

## 🏗️ 三、请求全生命周期指标（TTFT / TPOT / ITL / E2EL / Goodput）与容量推导图

```mermaid
flowchart LR
    subgraph Lifecycle["单请求时间轴: E2EL = TTFT + TPOT × (S_out - 1)"]
        T0["收到请求 t=0"] -->|"网关路由 + 排队 + Prefill 计算"| T1["吐出第 1 个 Token (TTFT = 220ms)"]
        T1 -->|"ITL_1 (10ms)"| T2["Token 2"]
        T2 -->|"ITL_2 ... ITL_N (严防 Prefill 插队抖动!)"| TN["吐出第 512 个 Token (E2EL = 5.33s)"]
    end

    subgraph Sizing["从业务 QPS 到 TPM / PTU / GPU 卡数的四步标准推导"]
        S1["Step 1: 算系统 TPS & TPM<br/>TPM_in = 60 × QPS × S_in (73.73M)<br/>TPM_out = 60 × QPS × S_out (9.22M)<br/>总 TPM = 82.94M Tokens/min"]
        S2["Step 2: 算云端等效 PTU<br/>Output 按 4× 权重 + 70% Prefix 抵扣<br/>等效 PTU TPM = 84.79M"]
        S3["Step 3: 算 Little's Law 并发<br/>B_active = QPS × E2EL<br/>= 300 × 5.33s = 1,599 路在途序列"]
        S4["Step 4: 算 Goodput 与有效成本<br/>Goodput = 99.6% (P99 TTFT & ITL 双达标)<br/>有效成本 $0.024/1M · 28× H200 ($2.02M)"]
        S1 --> S2 --> S3 --> S4
    end

    Lifecycle --> Sizing
```

---

## ✅ 四、生产落地核对清单（SA Pre-Production Checklist）

- [ ] **所有容量表格同时列出 `QPS`、`TPM_in`、`TPM_out`、`E2EL` 与 `B_active = QPS × E2EL`**，严禁把 `QPS` 直接填进 `Batch Size`；
- [ ] **云端 `PTU` 采购预算必须将 `Output TPM` 乘以云厂商折算权重（`3×–4×`）**，并计入静态前缀缓存抵扣率；
- [ ] **监控大盘用 `P99 ITL`（逐词间隔）和 `Goodput`（双 SLA 达标率）替代请求均值 `TPOT`**；
- [ ] **客户端断开连接（如用户切走页面或 IDE 继续打字）时，网关必须在 `< 5 ms` 内向后端引擎发送 `Cancel/Abort` 释放 KV 槽位**。
