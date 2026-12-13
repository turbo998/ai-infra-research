# 企业级多轮工具调用 Agent（`MCP / Function Calling`）等待外部 I/O 期间的 `Little's Law` 显存膨胀与 `<EOS_TOOL>` 触发 Host Pinned DDR5 零拷贝 KV 换出精算指南（`#923`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-agent-mcp-tool-wait-littles-law-ddr5-kv-swap-923-faq.en.md`)](enterprise-agent-mcp-tool-wait-littles-law-ddr5-kv-swap-923-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#538`)**: **[打开多轮 MCP Agent 工具等待 Little's Law 显存膨胀与 DDR5 零拷贝换出 H5 沙盘](../h5/agent-mcp-tool-wait-ddr5-kv-swap-923-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-agent-mcp-tool-wait-littles-law-ddr5-kv-swap-923-sizer.html](../reports/enterprise-agent-mcp-tool-wait-littles-law-ddr5-kv-swap-923-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-agent-mcp-tool-wait-littles-law-ddr5-kv-swap-923-cards.html](../reports/enterprise-agent-mcp-tool-wait-littles-law-ddr5-kv-swap-923-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [TPM/TPS 与 Little's Law (`#915`)](enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-faq.md) · [超长上下文三级 KV 池 (`#922`)](enterprise-long-context-2d-usp-ulysses-zigzag-tiered-kv-922-faq.md)

![Enterprise Multi-Turn MCP Agent Tool-Wait DDR5 KV Swap Summary](../../assets/svg/enterprise-agent-mcp-tool-wait-littles-law-ddr5-kv-swap-923-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟看透 Agent 集群显存为何莫名爆满）

在企业多轮工具调用 Agent（如 `MCP / Function Calling` 调数据库 SQL、查 ERP 接口、跑沙箱代码或抓取网页）生产集群中，架构师经常遇到一个诡异现象：**“GPU SM 算力利用率才 25%，但 HBM 显存池却 100% 爆满，新请求全部排队超时！”**

1. **根因剖析：外部工具 I/O 等待期（`4.5 秒`）在 `Little's Law` 下制造了 `73.8%` 的 HBM 空等黑洞！**
   - 在一轮典型的 `24K` 上下文 Agent 交互中，大模型生成工具调用指令（如 `{"tool": "run_sql", ...}`）只需要 **`T_GPU = 1.6 秒`**，但等待外部数据库/ERP/浏览器返回结果却需要 **`T_tool_wait = 4.5 秒`**！
   - **如果期间死占 HBM 不释放（Pin-in-HBM）**：根据 **Little's Law ($B_{\text{active}} = \lambda_{\text{turn}} \times W$)**，在 `250 Turn-QPS` 下，同时驻留 HBM 的序列数从纯计算所需的 `400` 路暴涨 `3.81×` 至 **`1,525` 路（其中 `1,125` 路、即 `73.8%` 的昂贵 HBM 显存正在干等外部 HTTP 响应！）**；
   - **如果直接丢弃 KV、等工具返回再重算（Evict & Recompute）**：虽然省了等待期显存，但工具刚返回就要把 `24K` 历史重新算一遍 Prefill，每轮白白增加 **`1,580 ms` 的首字延迟**！
2. **破局架构：“`<EOS_TOOL>` 触发 `5.2 ms` `PCIe Gen5` 零拷贝换出至主机 Pinned DDR5 + 网关响应头预热（Pre-Warm）”**：
   - 当推理引擎吐出工具调用结束符 **`<EOS_TOOL>`** 的瞬间，不傻等外部 HTTP，也不用丢弃重算，而是立即通过 `PCIe Gen5 x16 DMA`（实测 `52 GB/s`）在 **`5.2 ms`** 内将该会话的增量 KV 块异步拷贝到廉价的主机 `Pinned DDR5` 内存（`$3/GB` vs. HBM3e 的 `$200+/GB`），并立即释放 GPU HBM 槽位给其他正在计算的请求；
   - 当外部 MCP 工具开始返回 HTTP 响应头（Response Header）时，网关提前 `10 ms` 通知原节点将 KV 从 DDR5 零拷贝预取回 HBM（仅需 `5.2 ms`），使活跃 HBM 槽位从 `1,525` 路骤降至 **`415` 路（削减 `-72.8%`）**，下一轮恢复 `P99 TTFT` 从重算的 `1,580 ms` 压至 **`180 ms`（快 `8.78×`）**，集群从 `72× H200`（`$5.18M`）缩至 **`20× H200`（`$1.44M`，3 年净省 `$3.74M / -72.2%`）**！

| 核心评估指标（`250 Turn-QPS @ 24K` · `1.6s` GPU + `4.5s` 外部工具等待） | ⛔ 反模式 A：等待外部 API 期间死占 HBM | ⚠️ 反模式 B：直接丢弃 KV，工具返回后重算 | ✅ **推荐架构：`<EOS_TOOL> 触发 5.2ms DDR5 零拷贝换出 + 预热`** | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **单轮占据 GPU HBM 的等效时长 $W_{\text{HBM}}$** | `6.10 s`（含 `4.5s` 外部 HTTP 干等） | `2.95 s`（含重算 `24K` Prefill 惩罚） | **`1.66 s`（仅 `1.6s` GPU + `2×5.2ms` PCIe DMA）** | **HBM 占用时长压缩 `3.67×`** |
| **Little's Law 同时驻留 HBM 序列数 `B_active`** | `1,525 路`（`73.8%` 显存空等外部 I/O） | `738 路` | **`415 路`（削减 `-72.8%` 活跃 HBM 槽位）** | **释放 `1,110` 路 HBM 并发空间** |
| **工具返回后下一轮恢复 `P99 TTFT`** | `175 ms`（但需 3.6× 显卡买单） | `1,580 ms`（$O(S^2)$ 重算严重卡顿） | **`180 ms`（网关响应头触发 `5.2ms` 提前预取）** | **比驱逐重算提速 `8.78×`** |
| **所需 H200 规模与 3 年总 TCO** | `72× H200`（`$5.18M`） | `44× H200`（`$3.17M`） | **`20× H200`（`$1.44M`）** | **省卡 `52` 张（`-72.2%`），3 年净省 `$3.74M`** |

---

## 🏗️ 二、`<EOS_TOOL>` 触发主机 DDR5 零拷贝换出与 MCP 网关预热时序图

```mermaid
flowchart LR
    T1["1. GPU 生成工具调用 JSON (1.6s)<br/>吐出 <EOS_TOOL> 停止符"] --> SwapOut["2. PCIe Gen5 零拷贝换出 (5.2ms)<br/>将 24K KV 异步 DMA 至主机 Pinned DDR5<br/>立即释放 GPU HBM 槽位!"]

    SwapOut --> ToolWait["3. 外部 MCP 工具执行期 (4,500 ms)<br/>查 SQL / 调 ERP / 跑沙箱 / 抓网页<br/>KV 安静躺在廉价主机 DDR5 (占用 0 GB HBM!)"]

    ToolWait --> PreWarm["4. MCP 网关收到 HTTP 响应头瞬间<br/>提前发送 Pre-Warm 信号 + Envoy GIE 粘性路由<br/>5.2ms DMA 拉回原 GPU HBM"]

    PreWarm --> T2["5. 仅对新增工具返回结果跑增量 Prefill<br/>恢复 P99 TTFT = 180 ms (比 1,580ms 重算快 8.78×!)"]
```

---

## ✅ 三、生产落地核对清单（SA Pre-Production Checklist）

- [ ] **凡是外部工具耗时 `> 100 ms` 的多轮 Agent 严禁保持长连接占住 GPU HBM**：必须在 `<EOS_TOOL>` 处结束当前推理请求并将 KV 卸载至主机 `Pinned DDR5`；
- [ ] **前置 `Envoy AI Gateway (K8s GIE)` 会话粘性路由**，确保工具返回后的下一轮请求 `100%` 回到持有该会话 DDR5 缓存的同一台计算节点；
- [ ] **在 MCP 工具网关层实现流式响应头预热（Header Pre-Warm）**，在读取工具返回的 JSON Body 同时提前触发 `PCIe DMA` 换入。
