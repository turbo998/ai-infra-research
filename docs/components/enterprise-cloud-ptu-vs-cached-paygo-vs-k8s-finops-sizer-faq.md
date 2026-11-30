# 企业云端大模型 Token FinOps 精算：预置吞吐（`Azure Foundry PTU / AWS Bedrock / 阿里云百炼 PTU`）归一化 `TPM` 换算公式（输出权重 `W_out=4.0×` + 前缀缓存 `75%` 抵扣）、`P65 保底 PTU + PAYGO 波峰溢出` 与 `AKS/K8s 自建` 三阶成本拐点指南（`#671`）

> **阅读指南（3 分钟看懂核心结论，10 分钟掌握归一化 PTU 手算公式与三阶成本拐点）**
> - **交互式 H5 精读页**：[打开 `cloud-ptu-vs-cached-paygo-vs-k8s-finops-sizer-lab.html`](../h5/cloud-ptu-vs-cached-paygo-vs-k8s-finops-sizer-lab.html)
> - **交互式容量计算器（Sizer）**：[打开 `enterprise-cloud-ptu-vs-cached-paygo-vs-k8s-finops-sizer.html`](../reports/enterprise-cloud-ptu-vs-cached-paygo-vs-k8s-finops-sizer.html)
> - **7-Card 4:5 视觉评测报告**：[打开 `enterprise-cloud-ptu-vs-cached-paygo-vs-k8s-finops-sizer-cards.html`](../reports/enterprise-cloud-ptu-vs-cached-paygo-vs-k8s-finops-sizer-cards.html)
> - **English Version**: [Read the English Guide (`#671`)](./enterprise-cloud-ptu-vs-cached-paygo-vs-k8s-finops-sizer-faq.en.md)

![Cloud PTU vs Cached PAYGO vs K8s FinOps Sizer Summary](../../assets/svg/enterprise-cloud-ptu-vs-cached-paygo-vs-k8s-finops-sizer-faq-summary.svg)

---

## 一、执行摘要与核心结论（3 分钟速览）

当企业 AI 平台月消耗规模达到 **`180 亿 Tokens/月`（`6 亿 Tokens/天`，其中 `144 亿` Input + `36 亿` Output，早晚业务高峰是全天均值的 `3.4 倍`，且包含 `75%` 共享系统提示词与 RAG 知识库前缀）** 时，Cloud & AI Solution Architect 在帮客户规划云服务采买（**Serverless 按量 `PAYGO`** vs. **预留吞吐 `PTU`** vs. **`AKS/K8s` 托管自建**）时，最常遇到两大预算失控陷阱：

1. **戳破企业云端 Token 采买的三大亏损误区**：
   - **误区 1（无缓存裸调商业 `PAYGO` = `$86,400/月`）**：未对固定 System Prompt / 工具定义 / RAG 文档块做前缀对齐，每轮请求按全价重复支付 `75%` 共享前缀，且在公有云早高峰遭遇多租户排队导致 `P99 TTFT` 飙升。
   - **误区 2（按 `100%` 峰值一分钟并发买满 `PTU` = `380 PTUs` · `$98,800/月`）**：由于企业流量呈典型的“双驼峰（`09:30–11:30` 与 `14:00–17:00`）+ 夜间周末低谷”，按 `3.4×` 峰值买满 `380 PTUs` 会导致全月 **`68.2%` 的预留容量在夜间与周末空转浪费**，单百万 Token 综合成本反而倒挂至 `$5.49/1M`！
   - **误区 3（忽略 Output Token 的 `3×–4×` PTU 算力折算权重，上线即报 `HTTP 429`）**：在公有云预置吞吐（`PTU`）计量中，**每生成 `1` 个 Output Token 消耗的 `PTU` 配额是 `1` 个 Input Token 的 `3.0–4.0 倍`**！若简单按 `Input TPM + Output TPM` 买卡，一旦遇到长输出的代码生成或思维链推理，集群会在峰值出现 `21.5%` 的 `HTTP 429 TooManyRequests` 报错！
2. **破局黄金标准：掌握“归一化 `TPM` 折算公式” + AI Gateway（`Azure APIM / Envoy AI Gateway / LiteLLM`）“`P65 保底 PTU (110 PTUs) + 35% 波峰自动溢出 Cached PAYGO`”，将纯云端月账单从 `$98,800` 砍至 `$36,800/月`（立省 `62.8%`，年省 `$74.4 万` 且 `0.0%` 429 报错）；当稳态日均负载率跨越 `62%` 拐点时，切换至“`AKS/K8s 自建 8× H200 + 云端波峰溢出`”，将月成本进一步压至 `$24,200/月`（净省 `72.0%`，`$1.34/1M`）！**

```mermaid
flowchart LR
    Traffic["180亿 Tokens/月 企业流量\n(4:1 输入输出 · 3.4x 早晚波峰 · 75% 共享前缀)"] --> GW["统一 AI Gateway\n(Azure APIM / Envoy GIE / LiteLLM)"]
    GW -->|"P65 稳态基荷 (吃满 75% 前缀缓存抵扣)"| PTU["保底预留池: 110 PTUs 或 8×H200 AKS\n(全天平均利用率拉满至 84.5%–88.2%)"]
    GW -->|"Top 35% 尖峰毫秒级无感溢出 (0% HTTP 429)"| Burst["弹性溢出池: Cached Serverless PAYGO\n(仅在工作日 3h 高峰按量付费)"]
    PTU --> Out["云原生 PTU+溢出: $36.8K/月 (-62.8%)\nAKS 混合自建: $24.2K/月 (-72.0% · $1.34/1M)"]
    Burst --> Out
```

---

## 二、灵魂拷问 Q&A（架构师 PTU 折算公式与三阶成本拐点手算）

### Q1：为什么不能直接用 `(Input TPM + Output TPM)` 除以单 PTU 标称值？正确的云端归一化 `TPM` 与 `PTU` 手算公式是什么？

在公有云托管大模型（如 `Azure OpenAI / Foundry PTU`、`AWS Bedrock Provisioned Throughput`、`阿里云百炼 PTU`）中，Decode 生成受 HBM 带宽限制，单 Token 占用的 GPU 时间远高于并行 Prefill；同时命中缓存的前缀免除了重复 Prefill 算力。因此，架构师必须使用 **归一化每分钟词元数（Normalized TPM）** 公式：
$$\text{TPM}_{\text{norm}} = \text{TPM}_{\text{in\_miss}} + \left(1 - d_{\text{cache}}\right) \cdot \text{TPM}_{\text{in\_hit}} + W_{\text{out}} \cdot \text{TPM}_{\text{out}}$$
$$\text{Required\_PTUs} = \left\lceil \frac{\text{TPM}_{\text{norm}}}{\text{TPM}_{\text{per\_PTU}}} \right\rceil$$
以 **`180 亿 Tokens/月`（`144 亿` Input + `36 亿` Output，峰值系数 `3.4×`，单 PTU 基准配额 `6,000 Normalized TPM`）** 为例：
1. **峰值分钟原始流量**：
   - $\text{TPM}_{\text{in\_peak}} = \frac{14.4\times 10^9}{30 \times 1440} \times 3.4 = \mathbf{1,133,333\text{ Input TPM}}$
   - $\text{TPM}_{\text{out\_peak}} = \frac{3.6\times 10^9}{30 \times 1440} \times 3.4 = \mathbf{283,333\text{ Output TPM}}$
2. **未开启前缀缓存 vs. 开启 `75%` 前缀缓存抵扣（$d_{\text{cache}} = 0.75$，$W_{\text{out}} = 4.0$）**：
   - **无缓存 `100%` 峰值归一化流量**：$1.133\text{M} + 4.0 \times 0.283\text{M} = \mathbf{2.267\text{M Normalized TPM}} \implies \lceil 2,266,666 / 6,000 \rceil = \mathbf{380\text{ PTUs}}$（按 `$260/PTU/月` 计高达 **`$98,800/月`**）。
   - **开启 `75%` 前缀缓存 + 按 `P65` 稳态基荷（峰值 `40.5%` 处）定容 `PTU`**：
     - 峰值归一化流量先因前缀缓存降至：$1.133\text{M} \times (0.25 + 0.75 \times 0.25) + 4.0 \times 0.283\text{M} = 0.496\text{M} + 1.133\text{M} = \mathbf{1.629\text{M Normalized TPM}}$。
     - 仅按 `P65` 基荷采购 **`110 PTUs`（承载 `660,000 Normalized TPM`，月费 `$28,600`）**，将工作日早晚高峰超出的 `35%` 尖峰通过 `Azure APIM / Envoy` 自动溢出至 `Cached PAYGO`（月溢出费仅 `$8,200`），总成本瞬间压至 **`$36,800/月`（节省 `62.8%`）**！

---

### Q2：企业在什么业务水位下该用 `Serverless PAYGO`、什么水位上 `P65 PTU + PAYGO 溢出`、什么水位该切 `AKS/K8s 自建 GPU`？

| 平台采买与架构模式 | 适用全天平均负载率 (`Duty Cycle`) | 预留 `PTU` / 自建 GPU 规模 | `PTU` / GPU 平均利用率 | `HTTP 429` 限流报错率 | 月度总成本 (`18B Tokens/月`) | 综合单百万词成本 (`Blended $/1M`) |
| --- | --- | --- | --- | --- | --- | --- |
| **1. 纯按量无缓存 (`Uncached PAYGO`)** | `< 15%` 极低频探索期 | `0 PTU` | — | `0.0%` (有公有云排队抖动) | `$86,400 / 月` | `$4.80 / 1M` |
| **2. 按 100% 峰值买满 `PTU` (`100%-Peak PTU`)** | 不推荐（夜间 68% 闲置） | `380 PTUs` | `31.8%` | `0.0%` | `$98,800 / 月` | `$5.49 / 1M` |
| **3. `P65 保底 PTU + Cached PAYGO 溢出`** | **`25% – 62%` 主流企业生产池** | **`110 PTUs` + 弹性 PAYGO** | **`84.5%`** | **`0.0%` (网关无感降级)** | **`$36,800 / 月` (`-62.8%`)** | **`$2.04 / 1M`** |
| **4. `AKS/K8s 自建 8×H200 + 云端波峰溢出`** | **`> 62%` 高稳态或数据不出域** | **`8× H200` (`vLLM/SGLang`)** | **`88.2%`** | **`0.0%`** | **`$24,200 / 月` (`-72.0%`)** | **`$1.34 / 1M`** |

---

## 三、生产落地核对清单（Pre-Production Checklist）

- [ ] **用归一化公式（$W_{\text{out}} = 4.0$）重算所有 `PTU` 申请单**：严禁把输出 Token 与输入 Token 按 `1:1` 相加，防止长思维链/代码输出打爆 `PTU` 触发 `429`。
- [ ] **强制规范 Prompt 模板顺序（静态 System Prompt → 工具 Schema → 共享 RAG 文档 → 动态用户问题）**：确保前 `75%` Token 100% 触发云端 `Prompt Caching` 或自建 `Radix/APC` 缓存抵扣。
- [ ] **在 `Azure APIM / LiteLLM / Envoy AI Gateway` 配置 `PTU → PAYGO` 零感知溢出策略**：当 `PTU` 剩余配额低于 `10%` 或返回 `429 / Retry-After` 时，在 `<2 ms` 内自动将请求切流至同区域 `PAYGO` 部署。
- [ ] **利用夜间与周末空闲 `PTU / 自建 H200` 消化 `T+1` 批处理任务**：将合规审计、知识库建图、评测集回归调度在 `22:00–07:00` 运行，把预留算力综合利用率推升至 `>85%`。
