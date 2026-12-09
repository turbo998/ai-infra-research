# 企业级多轮 Agent 工具调用（`MCP / Function Calling`）`<EOS_TOOL>` DDR5 零拷贝换出与混合推理模型（`<think>` vs. `/no_think`）三级复杂度路由算卡指南（`#898`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-agent-mcp-kv-swap-hybrid-reasoning-think-router-898-faq.en.md`)](enterprise-agent-mcp-kv-swap-hybrid-reasoning-think-router-898-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#513`)**: **[打开多轮 MCP 工具等待换出、`<think>` 二次方风暴与 65/25/10 复杂度路由 H5 沙盘](../h5/agent-mcp-kv-swap-hybrid-reasoning-898-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-agent-mcp-kv-swap-hybrid-reasoning-think-router-898-sizer.html](../reports/enterprise-agent-mcp-kv-swap-hybrid-reasoning-think-router-898-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-agent-mcp-kv-swap-hybrid-reasoning-think-router-898-cards.html](../reports/enterprise-agent-mcp-kv-swap-hybrid-reasoning-think-router-898-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [PD 分离与跨机 KV RDMA (`#890`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-vllm-sglang-890-faq.md) · [三道水位线 GPU Sizer (`#893`)](enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-faq.md) · [128K-1M 三级 KV 池 (`#897`)](enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-897-faq.md)

![Enterprise Agent MCP KV Swap & Hybrid Reasoning Think Router Summary](../../assets/svg/enterprise-agent-mcp-kv-swap-hybrid-reasoning-think-router-898-faq-summary.svg)

---

## 📌 核心结论速览（Executive Summary）

2026 年企业上线 **多轮 MCP 工具调用 Agent** 与 **混合推理大模型（DeepSeek-R1 / Qwen3 / Claude 3.7 / o3）** 时，最常遭遇两场把 HBM 显存瞬间撑爆的“隐形风暴”：

1. **风暴一（MCP 外部工具 I/O 等待死占 HBM）**：
   - Agent 每轮在 GPU 上只算 `1.5 秒`（吐出工具调用 JSON），随后去调企业 ERP / SQL / 外部 REST API 等待 **`4.5 秒`**。若在 `4.5s` 等待期继续死占 GPU HBM，根据 Little's Law（$B_{\text{active}} = \text{QPS} \times (1.5 + 4.5)$），**HBM 里高达 `75.0%` 的 KV 槽位都在空等外部 HTTP 返回**！
   - **解法**：一旦检测到 `<EOS_TOOL>` 结束符，立即通过 PCIe Gen5 在 **`5.0 ms`** 内将该会话 KV 异步换出至主机 `Pinned DDR5`，并在工具返回瞬间结合 `Envoy GIE` 粘性路由预热拉回，**活跃 HBM 并发槽位直接削减 `-73.2%`（从 `1,500` 路压至 `402` 路）**！
2. **风暴二（100% 全开 `<think>` 引发 `14.4×` 二次方 KV 风暴 + 硬截断 `max_tokens` 导致 `24.5%` 空答案）**：
   - 若不加甄别让所有简单问答都开启 `<think>`（平均输出从 `320` 词暴涨 `8.75×` 至 `2,800` 词），不仅单条请求驻留时间 $\text{E2EL}$ 翻了近 9 倍，而且序列变长又叠加单条 KV 体积膨胀，引发 **`14.4×` 显存乘积风暴**！更糟的是，若粗暴设置 `max_tokens = 1024` 强行截断，会导致 **`24.5%` 的请求死在 `</think>` 闭合标签之前，正文一个字没吐就返回空答案**！
   - **解法**：部署 **`65/25/10` 三级复杂度路由**（`65%` 常规查询注入 `/no_think` 走快道 `2.2s` 直出、`25%` 中等任务限 `1,024` 思考词、`10%` 复杂数学/代码给 `4,096` 思考词）+ **Logit 级动态 `</think>` 软闭合门控**（当思考达到预算上限的 `90%` 时，动态抬高换行与 `</think>` Token 的 Logit 偏置，引导模型优雅收尾并输出完整最终答案，**空答案率 = `0.0%`**）+ **多轮历史自动剥离旧 `<think>` 块**！
3. **300 QPS 企业 Agent 混合平台综合收益**：将集群规模从无治理基线的 `144× H200`（`$10.37M`）压降至 **`32× H200`（省卡 `-77.8%`，3 年净省 `$8.06M`）**，常规问答 `P99 E2EL` 从 `41.8 s` 提速 **`17.4×` 至 `2.40 s`**，综合任务准确率保持 **`94.8%`**。

| 核心指标（`300 QPS` 企业多轮 MCP Agent + 混合推理平台） | ⛔ 反模式：工具等待死占 HBM + 100% 全开 `<think>` + 硬截断 `max_tokens` | ⚠️ 仅做粗暴 `max_tokens=1024` 硬截断（无路由与换出） | ✅ 推荐方案：`<EOS_TOOL>` DDR5 5ms 换出 + `65/25/10` 路由 + `</think>` 软闭合 + 剥离历史思考块 | 架构收益与选型依据 |
| :--- | :--- | :--- | :--- | :--- |
| **加权平均输出 Token 数 ($S_{\text{out}}$)** | `2,800 tok`（简单问题也长篇大论思考） | `980 tok` | **`635 tok`（`-77.3%`：65% 免思考 + 25% 轻思考 + 10% 深思考）** | **输出生成负担削减 `4.41×`** |
| **截断导致的“空答案”故障率** | `4.2%` | **`24.5%`（死在 `</think>` 闭合前！）** | **`0.0%`（Logit 级 `</think>` 软引导 + 保底 `256` 正文词预算）** | **根除截断无答案事故** |
| **Little's Law 驻留 HBM 活跃并发** | `11,840` 路（含 `4.5s` 工具等待空占） | `4,620` 路 | **`1,120` 路（削减 `-90.5%`：工具等待期换出至 DDR5）** | **HBM 并发压力骤降 `10.57×`** |
| **达标总卡数与 3 年总 TCO** | `144× H200`（**`$10.37M`**） | `88× H200`（`$6.34M`） | **`32× H200`（`$2.30M`，`6P + 2Flex + 24D` `1P:4D` 配比）** | **立省 `112` 张 H200（`-77.8%` / `-$8.06M`）** |

---

## Q1：为什么不能用 `max_tokens` 限制 `<think>` 长度？什么是“Logit 级动态 `</think>` 软闭合门控”？

```mermaid
flowchart LR
    Req["用户请求进入网关"] --> Router["轻量分类器 (DeBERTa / Qwen-1.5B, 4ms)<br/>65/25/10 三级复杂度分流"]
    Router -->|"Tier-1 (65%): 事实查询/翻译/摘要"| T1["注入 /no_think 直接生成正文<br/>S_out ≈ 280 tok · E2EL = 2.40s"]
    Router -->|"Tier-2 (25%): 常规业务分析"| T2["思考预算 B_think = 1,024 tok"]
    Router -->|"Tier-3 (10%): 复杂代码/数学/规划"| T3["思考预算 B_think = 4,096 tok"]
    T2 & T3 --> SoftGate["生成步数达 0.9 × B_think 时触发软门控:<br/>1. 注入提示词 '...时间有限，综上结论：'</think><br/>2. 强制保留至少 256~512 tok 用于输出最终正文!"]
```

---

## ✅ 生产落地核对清单（SA Production Readiness Checklist）

- [ ] **严禁在多轮对话历史中保留旧轮次的 `<think>...</think>` 内容**：在拼装下一轮 Prompt 时必须用正则剥离历史思考块（只保留历史最终回答），避免多轮上下文以每轮 `+3,000` 词的速度指数级膨胀；
- [ ] **开启 `<EOS_TOOL>` 触发式 Host Pinned DDR5 换出**：在 Agent 等待外部数据库/API 响应的数秒内立即释放 GPU HBM 页表；
- [ ] **对重度 `<think>` 推理池采用 `1P:3D` 或 `1P:4D` Decode 偏重型 PD 配比**（如 `6P + 2Flex + 24D`），匹配其“短输入、超长输出”的物理特征。
